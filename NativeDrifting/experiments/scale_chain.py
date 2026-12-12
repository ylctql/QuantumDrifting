"""NATIVE-023. Two-layer Ising processes, exact Born kernel, finite-copy training."""
import math

import numpy as np
from numba import njit

from shared_circuits import Student, features, rng_for
from shared_training import BudgetEnd, Device, matching_gradient, screened_gradient


@njit(cache=True)
def overlap(q, t, n):
    """|Tr(Q^dagger T)/2^n|^2. Cyclicity fuses the first RX layers.

    Across a spatial cut keep the three spins at -Dq1, Dt2-Dq2 and Dt1.
    Each ZZ transfer is the tensor product of three 2-by-2 matrices.
    """
    h = 3*n-1
    v = np.ones(8, np.complex128)
    for i in range(n):
        if i:
            e = 2*n+i-1
            zz = (-q[e], t[h+e]-q[h+e], t[e])
            for j in range(3):
                a = np.exp(-0.5j*zz[j])
                b = a.conjugate()
                m = 1 << j
                for k in range(8):
                    if not k & m:
                        x, y = v[k], v[k+m]
                        v[k], v[k+m] = a*x+b*y, b*x+a*y
        x0, x1, x2 = -q[h+i]/2, t[h+i]/2, (t[i]-q[i])/2
        c0, c1, c2 = math.cos(x0), math.cos(x1), math.cos(x2)
        s0, s1, s2 = -1j*math.sin(x0), -1j*math.sin(x1), -1j*math.sin(x2)
        e = n+i
        p0 = np.exp(0.5j*q[e])
        p1 = np.exp(-0.5j*(t[h+e]-q[h+e]))
        p2 = np.exp(-0.5j*t[e])
        for k in range(8):
            a, b, c = k & 1, (k >> 1) & 1, k >> 2
            rx = (s0 if a != b else c0)*(s1 if b != c else c1)*(s2 if c != a else c2)
            z = (p0.conjugate() if a else p0)*(p1.conjugate() if b else p1)*(p2.conjugate() if c else p2)
            v[k] *= .5*rx*z
    return min(1., abs(v.sum())**2)


@njit(cache=True)
def paired(q, t, n):
    out = np.empty(len(q))
    for i in range(len(q)):
        out[i] = overlap(q[i], t[i], n)
    return out


@njit(cache=True)
def distance(q, t, n, within):
    total = 0.
    count = 0
    for i in range(len(q)):
        for j in range(i if within else len(t)):
            total += math.sqrt(1-overlap(q[i], t[j], n))
            count += 1
    return total/count


def teacher_weights(seed, n):
    rng = rng_for(*seed, 0)
    h = 3*n-1
    coeff = np.vstack((rng.uniform(-.30, .30, h),
                       rng.choice([-1, 1], (3, h))*np.array([[.28], [.22], [.12]])))
    return 2*np.tile(coeff, (1, 2))


class Angles(Student):
    def draw(self, rng, size):
        return self.design(rng, size) @ self.weights


def models(seed, n):
    init = rng_for(*seed, 4, 1).normal(0, .2, (4, 6*n-2))
    teacher = Angles("shared", init, n)
    teacher.weights = teacher_weights(seed, n)
    return teacher, Angles("shared", init, n)


class Panels:
    """Scoring only. No scores or exact probabilities enter either learner."""
    def __init__(self, spec, seed, n):
        teacher, student = models(seed, n)
        self.n, self.panels = n, []
        norm = rng_for(*seed, 60)
        a, b = (teacher.draw(norm, spec["normalizer_pairs"]) for _ in range(2))
        self.spread = float(np.sqrt(1-paired(a, b, n)).mean())
        if not 0 < self.spread <= 1:
            raise ValueError("Invalid teacher dispersion")
        for i in range(2):
            a = teacher.draw(rng_for(*seed, 61, i), spec["panel"])
            x = student.design(rng_for(*seed, 62, i), spec["panel"])
            self.panels.append((a, distance(a, a, n, True), x))

    def score(self, weights):
        out = []
        for a, d, x in self.panels:
            b = x @ weights
            out.append((2*distance(a, b, self.n, False)-d-distance(b, b, self.n, True))/self.spread)
        return out


class Meter(Device):
    def __init__(self, teacher, student, seed, limit):
        super().__init__(teacher, student, seed, limit)
        self.shifts = [[0, 0], [0, 0]]
        self.capped = [0, 0]

    def read(self, side, events, indices, queries, shots, local):
        if local:
            raise ValueError("Global reads only")
        source, used = events
        shifted = isinstance(shots, int)
        if not shifted:
            self.capped[side] += len(used)-len(indices)
        requested = np.broadcast_to(shots, (len(indices),))
        remaining = self.limit-sum(self.reads)
        demand = int(requested.sum())
        paid = requested if demand <= remaining else np.clip(
            remaining-requested.cumsum()+requested, 0, requested)
        np.add.at(used, indices, paid)
        if not side:
            self.peak = max(self.peak, int(used.max(initial=0)))
            if self.peak > 128:
                raise ValueError("Teacher replay limit")
        self.reads[side] += min(remaining, demand)
        if demand > remaining:
            raise BudgetEnd
        p = paired(queries, source[indices], self._student.n)
        bits = self._streams[2].binomial(shots, p)
        if shifted:
            # In the QDM diagnostic stream only scalar calls are shifted.
            self.shifts[side][0] += int(bits.sum())
            self.shifts[side][1] += demand
        return bits

    def bill(self):
        b = super().bill()
        n = self._student.n
        b.update(over_cap=self.capped.copy(), teacher_cx=4*(n-1)*b["teacher"],
                 student_cx=4*(n-1)*(b["student"]+b["inverse"]), bell_cx=2*n*b["inverse"])
        return b


def gradient(rule, device, design, col, screen):
    a = design @ device._student.weights
    d = np.zeros(a.shape[1])
    d[col] = np.pi/2
    pair = (a+d, a-d)
    shots = 32//len(a)
    if rule == "qdm":
        raw = (screened_gradient(device, 0, a, pair, shots, False, screen)
               - screened_gradient(device, 1, a, pair, shots, False, screen))
    else:
        raw = matching_gradient(device, a, pair, shots, False)
    return design.T @ raw / len(a)


def advance(spec, seed, n, rule, cap, prev=None, one_sweep=False, diagnostic=False):
    teacher, model = models(seed, n)
    if diagnostic:
        seed = (*seed, 70)
    dev = Meter(teacher, model, (*seed, 2), cap)
    latent, perm, screen = (rng_for(*seed, i) for i in (3, 4, 5))
    streams = dev._streams+[latent, perm, screen]
    width = 6*n-2
    rate, batch = spec["rates"][rule], spec["batch"][rule]
    steps, order = 0, np.arange(width)
    first, second = np.zeros_like(model.weights), np.zeros_like(model.weights)
    if prev is not None:
        if prev["executed"]["inverse"] >= cap:
            raise ValueError("Non-increasing cap")
        order = np.array(prev["order"])
        steps = prev["updates"]
        model.weights, first, second = (np.asarray(prev[k]) for k in ("weights", "first", "second"))
        for r, s in zip(streams, prev["rng"], strict=True):
            r.bit_generator.state = s
        b = prev["paid"]
        dev.reads = [b["teacher"], b["student"]]
        dev.opened, dev.capped = b["handles"].copy(), b["over_cap"].copy()
        dev.peak, dev.rejections = b["max_replay"], b["rejected"]
    while True:
        before = dev.bill()
        states = [r.bit_generator.state for r in streams]
        if before["inverse"] == cap or (one_sweep and steps == width):
            break
        new_order = perm.permutation(width) if steps % width == 0 else order
        col = new_order[steps % width]
        design = model.design(latent, batch)
        try:
            g = gradient(rule, dev, design, col, screen)
        except BudgetEnd:
            break
        order = new_order
        t = steps//width + 1
        first[:, col] = .9*first[:, col]+.1*g
        second[:, col] = .999*second[:, col]+.001*g*g
        model.weights[:, col] += rate*(first[:, col]/(1-.9**t))/(np.sqrt(second[:, col]/(1-.999**t))+1e-8)
        steps += 1
    return dict(updates=steps, weights=model.weights.tolist(), first=first.tolist(), second=second.tolist(),
                order=order.tolist(), rng=states, paid=before, executed=dev.bill())


def diagnostic(spec, seed, n, panels):
    """One new sweep and repeated fixed gradients; no training-stream consumption."""
    teacher, model = models(seed, n)
    limit = spec["diagnostic_limit"]
    # Separate stochastic stream, same teacher, start, and hyperparameters.
    sweep = advance(spec, seed, n, "qdm", limit, one_sweep=True, diagnostic=True)
    if sweep["updates"] != 6*n-2:
        raise ValueError("Diagnostic budget exhausted on first sweep")
    bill = sweep["paid"]
    dev = Meter(teacher, model, (*seed, 71), limit-bill["inverse"])
    rng, screen = rng_for(*seed, 72), rng_for(*seed, 73)
    signal, noise = [], []
    for _ in range(spec["blocks"]):
        x = model.design(rng, spec["batch"]["qdm"])
        col = rng.integers(6*n-2)
        g = np.stack([gradient("qdm", dev, x, col, screen) for _ in range(spec["repeats"])])
        var = g.var(axis=0, ddof=1).sum()
        noise.append(var)
        signal.append(np.sum(g.mean(axis=0)**2)-var/len(g))
    r = rng_for(*seed, 74)
    size = spec["normalizer_pairs"]
    f = paired(model.draw(r, size), teacher.draw(r, size), n)
    return dict(sweep=bill, frozen=dev.bill(), shifts=dev.shifts, initial_f=float(f.mean()),
                noise=float(np.mean(noise)), signal=float(np.mean(signal)), spread=panels.spread,
                initial=panels.score(model.weights), oracle=panels.score(teacher.weights))
