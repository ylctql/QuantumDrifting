"""NATIVE-024. Paid process readouts only. No score panels or hidden teacher parameters."""
from functools import lru_cache

import numpy as np
from scipy.optimize import linear_sum_assignment

from budget_path import ExchangeBlocks, Meter, Shared, matrices
from shared_circuits import rng_for, spins
from shared_scoring import teacher_for
from shared_training import BudgetEnd, screened_gradient


@lru_cache(None)
def kernel_table(rule):
    # E[(H)_j/(m)_j] = F**j when H is the count of m independent Bell hits.
    if rule == "m2":
        return np.array([0., 2.])
    m = 7
    h = np.arange(m+1)
    c, power = .5, np.ones(m+1)
    result = np.zeros(m+1)
    for j in range(1, m+2):
        result += j*c*power
        if j <= m:
            power *= (h-j+1)/(m-j+1)
            c *= (j-.5)/(j+1)
    return result


def kernel(device, side, query, pair, shots, rng, rule):
    rows = np.repeat(np.arange(len(query)), shots)
    events = device.draw(side, len(rows))
    if rule == "exp":
        length = rng.poisson(2, len(rows))
        ix = np.flatnonzero(length+2*shots <= 128)
        passed = device.read(side, events, ix, query[rows[ix]], length[ix], False)
        keep = ix[passed == length[ix]]
        device.rejections += len(rows)-len(keep)
        weight = 2.
    else:
        keep = np.arange(len(rows))
        coeff = kernel_table(rule)
        hits = device.read(side, events, keep, query[rows], len(coeff)-1, False)
        weight = coeff[hits]
    out = np.zeros(len(rows))
    if len(keep):
        plus, minus = [device.read(side, events, keep, x[rows[keep]], shots, False) for x in pair]
        out[keep] = weight * (plus-minus)/(2*shots)
    return out.reshape(-1, shots).mean(axis=1)


def transport(device, side, query, pair, shots, local):
    m = len(query)
    events = device.draw(side, m)
    q = np.repeat(query, m, axis=0) if local else query
    scores = device.read(side, events, np.tile(np.arange(m), m), q, shots, local, table=not local)
    _, ids = linear_sum_assignment(-scores.reshape(m, m))
    hi, lo = [device.read(side, events, ids, x, shots, local) for x in pair]
    return (hi-lo)/(2*shots)


# Each row is an eigenket, in +,- order. Feature order is (site, output, input).
BASIS = np.array([[[1, 1], [1, -1]], [[1, 1j], [1, -1j]], np.sqrt(2)*np.eye(2)], complex)/np.sqrt(2)


def pauli_sweep(unitaries, n, rng, sweeps):
    """Stratified local process shadows from Born draws of whole bit strings."""
    size = len(unitaries)
    dim = 2**n
    shape = (size*sweeps, n, 9)
    settings = rng.random(shape).argsort(axis=2).transpose(0, 2, 1).reshape(-1, n)
    neg = rng.integers(2, size=settings.shape)
    kets = BASIS[settings % 3, neg]
    x = kets[:, 0]
    for i in range(1, n):
        x = (x[:, :, None]*kets[:, i, None, :]).reshape(len(x), -1)
    state = (unitaries @ x.reshape(size, -1, dim).transpose(0, 2, 1)).transpose(0, 2, 1).reshape(-1, dim)
    # Rotate each output into its measured basis without forming Kronecker matrices.
    for i in range(n):
        gate = BASIS[settings[:, i]//3].conj()
        state = (gate @ state.reshape(len(x), 2, dim//2)).transpose(0, 2, 1)
    cdf = np.cumsum(abs(state.reshape(-1, dim))**2, axis=1)
    idx = (cdf < rng.random((len(x), 1))).sum(axis=1).clip(max=dim-1)
    signed = (1-2*neg)*spins(n)[idx]
    result = np.empty(shape, float)
    np.put_along_axis(result, settings.reshape(-1, 9, n).transpose(0, 2, 1),
                      signed.reshape(-1, 9, n).transpose(0, 2, 1), axis=2)
    return result.reshape(size, sweeps, -1)


def moments(a, b):
    cross = a.T @ b
    return (a+b).mean(axis=0)/2, (cross+cross.T)/(2*len(a))


class ShadowMeter(Meter):
    def bill(self):
        b = super().bill()
        b.update(inverse=0, student_cx=4*(self._student.n-1)*b["student"], bell_cx=0)
        return b

    def charge(self, side, batch, count):
        remaining = self.limit-sum(self.reads)
        paid = min(remaining, count*batch)
        self.reads[side] += paid
        self.opened[side] += (paid+count-1)//count
        if side == 0:
            self.peak = max(self.peak, min(count, paid))
        if paid < batch*count:
            raise BudgetEnd

    def measure(self, queries):
        batch = len(queries)//3
        n = self._student.n
        # No hidden trajectory or probability leaves the device.
        self.charge(0, batch, 18)
        teacher = self._teacher.draw(self._streams[0], batch)
        target = pauli_sweep(teacher, n, self._streams[2], 2)
        self.charge(1, batch, 18)
        other = self._student.draw(self._streams[1], batch)
        residual = pauli_sweep(other, n, self._streams[2], 2)
        self.charge(1, batch, 27)
        derivative = pauli_sweep(queries, n, self._streams[2], 1)[:, 0]
        return target, residual, np.split(derivative, 3)


def shadow_gradient(device, queries, accumulator, steps, n):
    target, residual, (plain, hi, lo) = device.measure(queries)
    target_mean, target_outer = moments(*target.transpose(1, 0, 2))
    accumulator[0] += target_mean
    accumulator[1] += target_outer
    mu, outer = moments(*residual.transpose(1, 0, 2))
    direction = accumulator[0]/(steps+1)-mu + (2/n)*plain @ (accumulator[1]/(steps+1)-outer)
    return ((hi-lo)*direction).sum(axis=1)/2


def snapshot(model, steps, paid, accumulator):
    result = dict(updates=steps, weights=model.weights.tolist(), paid=paid)
    if accumulator and steps:
        result["moments"] = [(a/steps).tolist() for a in accumulator]
    return result


def advance(job, cap, prev=None, teacher_cap=None, *, fast=True, cache=None):
    """Restore a complete Adam step. Uncommitted prefixes are deterministically replayed."""
    seed = (job.base, job.cell, job.instance, job.replica)
    teacher = teacher_for(*seed[:3])
    n, k = teacher.n, job.k
    width = 2*(3*n-1)
    rate, local, batch, decay_at, factor = job.config
    shots = 32//batch
    rule = job.rule.split("_")[0]
    packed = teacher.family == "exchange" and not local and rule != "shadow"
    if fast and teacher.family == "exchange" and n == 6:
        from fair_exchange import SymmetricExchange
        offset = prev["paid"]["handles"][0] if prev else 0
        teacher = SymmetricExchange(teacher,cache,offset,rule == "shadow")
    elif packed:
        teacher = ExchangeBlocks(teacher)
    start = rng_for(*seed, k, 1).normal(0, .2, (k, width))
    chain = fast and packed and n == 6
    build = matrices
    student = Shared
    if fast:
        from fair_accel import FastStudent, FastMeter, matrices as build
        student = FastStudent
    model = student("shared", start, n)
    if rule == "shadow":
        device = ShadowMeter(teacher, model, (*seed, 2), cap)
    elif fast:
        device = FastMeter(teacher, model, (*seed, 2), cap, chain)
    else:
        device = Meter(teacher, model, (*seed, 2), cap)
    latent, perm, screen = [rng_for(*seed, i) for i in (3, 4, 5)]
    streams = [*device._streams, latent, perm, screen]
    accumulator = [np.zeros(9*n), np.zeros((9*n, 9*n))] if rule == "shadow" else []
    if prev is None:
        steps = 0
        order = np.arange(width)
        first, second = np.zeros_like(start), np.zeros_like(start)
    else:
        steps = prev["updates"]
        order = np.array(prev["order"])
        model.weights, first, second = [np.array(prev[name]) for name in ("weights", "first", "second")]
        for rng, state in zip(streams, prev["rng"], strict=True):
            rng.bit_generator.state = state
        b = prev["paid"]
        device.reads = [b["teacher"], b["student"]]
        device.opened = b["handles"].copy()
        device.peak, device.rejections = b["max_replay"], b["rejected"]
        if accumulator:
            accumulator = [np.array(v) for v in prev["sums"]]
        if sum(device.reads) >= cap:
            raise ValueError("Non-increasing cap")
    shifts = np.eye(width)*(.5*np.pi)
    teacher_point = None
    while True:
        before = device.bill()
        rng_states = [r.bit_generator.state for r in streams]
        if sum(device.reads) == cap:
            break
        new_order = perm.permutation(width) if steps % width == 0 else order
        col = new_order[steps % width]
        design = model.design(latent, batch)
        a = design @ model.weights
        angles = np.concatenate((a, a+shifts[col], a-shifts[col]))
        query = build(angles, n)
        try:
            if rule == "shadow":
                grad = shadow_gradient(device, query, accumulator, steps, n)
            else:
                def side_gradient(side):
                    src = (angles if chain else query) if side else (teacher.pack(query) if packed else query)
                    readers, pair = src[:batch], (src[batch:2*batch], src[2*batch:])
                    if rule == "qdm":
                        return screened_gradient(device, side, readers, pair, shots, local, screen)
                    if rule in ("ot", "dot"):
                        return transport(device, side, readers, pair, shots, local)
                    return kernel(device, side, readers, pair, shots, screen, rule)
                grad = side_gradient(0)
                if rule != "ot":
                    grad -= side_gradient(1)
        except BudgetEnd:
            break
        if teacher_cap and before["teacher"] <= teacher_cap < device.reads[0]:
            teacher_point = snapshot(model, steps, before, [])
        order = new_order
        g = design.T @ grad / batch
        t = steps//width + 1
        first[:, col] = .9*first[:, col] + .1*g
        second[:, col] = .999*second[:, col] + .001*g*g
        lr = rate*(factor if sum(device.reads) > decay_at else 1.)
        model.weights[:, col] += lr*(first[:, col]/(1-.9**t))/(np.sqrt(second[:, col]/(1-.999**t))+1e-8)
        steps += 1
    return dict(**snapshot(model, steps, before, accumulator), first=first.tolist(), second=second.tolist(),
                order=order.tolist(), rng=rng_states, paid_teacher=teacher_point, executed=device.bill(),
                sums=[a.tolist() for a in accumulator])
