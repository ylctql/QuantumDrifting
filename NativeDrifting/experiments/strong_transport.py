"""NATIVE-037. Finite-read, shared-generator adapters to the handoff OT losses."""
import numpy as np
from numba import njit
from scipy.optimize import linear_sum_assignment

from budget_path import ExchangeBlocks, Meter, Shared, matrices
from fair_accel import FastMeter, FastStudent, matrices as fast_matrices
from fair_exchange import SymmetricExchange
from fair_training import snapshot
from shared_circuits import rng_for
from shared_scoring import teacher_for
from shared_training import BudgetEnd


@njit(cache=True)
def sink_weights(fidelity, eps, iterations):
    """d <P(C), C>/dC, C=1-F. Backpropagate through the finite scaling loop.

    With 0<=C<=1 and eps=0.1 the Gibbs matrix is well scaled. Row/column
    normalizations in probability space give the same plan as log potentials.
    Each tape entry is B*P just after that normalization.
    """
    m = len(fidelity)
    cost = 1. - fidelity
    plan = np.exp(-cost / eps)
    tape = np.empty((2*iterations, m, m))
    for step in range(2*iterations):
        p = plan.T if step % 2 else plan
        for i in range(m):
            total = 0.
            for j in range(m):
                total += p[i, j]
            for j in range(m):
                tape[step, i, j] = p[i, j] / total
                p[i, j] = tape[step, i, j] / m
    # Adjoint of log(plan). The direct derivative of the cost adds plan.
    adj = plan * cost
    for step in range(2*iterations-1, -1, -1):
        a = adj.T if step % 2 else adj
        for i in range(m):
            total = 0.
            for j in range(m):
                total += a[i, j]
            for j in range(m):
                a[i, j] -= tape[step, i, j]*total
    return plan - adj/eps


def coverage(f, spec):
    # torch.max(dim=0) chooses the first maximizing index on ties.
    ids = np.argmax(f, axis=0)
    best = f[ids, np.arange(len(f))]
    floor = spec["floor"]
    return ids, spec["coverage"] * (best >= floor) / np.maximum(floor, best)


def direction(device, teacher_q, student_q, rule, spec):
    """Read noisy center tables, then fresh shifts. No exact overlaps here."""
    m, shots = spec["batch"], spec["shots"]
    col = np.arange(m)
    cols = np.tile(col, m)
    teacher = device.draw(0, m)
    center, hi, lo = np.split(teacher_q, 3)
    f = device.read(0, teacher, cols, center, shots, False, table=True).reshape(m, m)/shots

    def shift(side, events, ii, jj, plus, minus):
        a = device.read(side, events, jj, plus[ii], shots, False)
        b = device.read(side, events, jj, minus[ii], shots, False)
        return (a-b)/(2*shots)

    if rule == "cov":
        _, ids = linear_sum_assignment(-f)
        best, weight = coverage(f, spec)
        out = shift(0, teacher, col, ids, hi, lo)
        extra = shift(0, teacher, best, col, hi, lo)
        return out + np.bincount(best, weights=weight*extra, minlength=m)

    if rule not in ("sink", "sinkcov"):
        raise ValueError(rule)
    weights = m*sink_weights(f, spec["epsilon"], spec["iterations"])
    if rule == "sinkcov":
        best, weight = coverage(f, spec)
        weights[best, col] += weight
    plus, minus = [device.read(0, teacher, cols, q, shots, False, table=True) for q in (hi, lo)]
    grad = (weights * (plus-minus).reshape(m, m)).sum(1)/(2*shots)

    # Reprepare the same unshifted latent samples. Use one noisy estimate
    # per unordered pair; diagonal F(x,x)=1 has identically zero derivative.
    center, hi, lo = np.split(student_q, 3)
    events = center, np.zeros(m, int)
    device.opened[1] += m
    i, j = np.triu_indices(m, 1)
    g = np.eye(m)
    g[i, j] = g[j, i] = device.read(1, events, j, center[i], shots, False)/shots
    adj = sink_weights(g, spec["epsilon"], spec["iterations"])
    # The two appearances of theta in the self cost both contribute.
    self_weight = .5*m*(adj+adj.T)
    i, j = np.where(~np.eye(m, dtype=bool))
    deriv = shift(1, events, i, j, hi, lo)
    grad -= np.bincount(i, weights=deriv*self_weight[i, j], minlength=m)
    return grad


def advance(job, cap, spec, prev=None, teacher_cap=None, cache=None, fast=True):
    """Follow 024's RNG streams, one-coordinate Adam and paid-prefix rule."""
    rate, local, m, decay_at, factor = job.config
    if local or m != 8 or spec["shots"] != 4 or spec["batch"] != m:
        raise ValueError("Expected the locked global Bell configuration")
    seed = (job.base, job.cell, job.instance, job.replica)
    teacher = teacher_for(*seed[:3])
    n = teacher.n
    width = 6*n-2
    packed = teacher.family == "exchange"
    chain = fast and packed and n == 6
    if chain:
        offset = prev["paid"]["handles"][0] if prev else 0
        teacher = SymmetricExchange(teacher, cache, offset, False)
    elif packed:
        teacher = ExchangeBlocks(teacher)
    start = rng_for(*seed, job.k, 1).normal(0, .2, (job.k, width))
    student = (FastStudent if fast else Shared)("shared", start, n)
    args = teacher, student, (*seed, 2), cap
    device = FastMeter(*args, chain) if fast else Meter(*args)
    latent, perm = (rng_for(*seed, i) for i in (3, 4))
    streams = [*device._streams, latent, perm]
    order = np.arange(width)
    first, second = np.zeros_like(start), np.zeros_like(start)
    steps = 0
    if prev:
        steps, order = prev["updates"], np.array(prev["order"])
        student.weights, first, second = [np.array(prev[k]) for k in ("weights", "first", "second")]
        for rng, state in zip(streams, prev["rng"], strict=True):
            rng.bit_generator.state = state
        b = prev["paid"]
        device.reads = [b["teacher"], b["student"]]
        device.opened, device.peak = b["handles"].copy(), b["max_replay"]
        if cap <= sum(device.reads):
            raise ValueError("Non-increasing cap")
    shifts = np.eye(width)*(.5*np.pi)
    passive = None
    while True:
        before = device.bill()
        states = [r.bit_generator.state for r in streams]
        if sum(device.reads) == cap:
            break
        new_order = perm.permutation(width) if steps % width == 0 else order
        col = new_order[steps % width]
        z = student.design(latent, m)
        a = z @ student.weights
        theta = np.concatenate((a, a+shifts[col], a-shifts[col]))
        query = (fast_matrices if fast else matrices)(theta, n)
        try:
            grad = direction(device, teacher.pack(query) if packed else query,
                             theta if chain else query, job.rule, spec)
        except BudgetEnd:
            break
        if teacher_cap and before["teacher"] <= teacher_cap < device.reads[0]:
            passive = snapshot(student, steps, before, [])
        order = new_order
        g = z.T @ grad/m
        t = steps//width + 1
        first[:, col] = .9*first[:, col] + .1*g
        second[:, col] = .999*second[:, col] + .001*g*g
        lr = rate*(factor if sum(device.reads) > decay_at else 1.)
        student.weights[:, col] += lr*(first[:, col]/(1-.9**t))/(np.sqrt(second[:, col]/(1-.999**t))+1e-8)
        steps += 1
    return dict(**snapshot(student, steps, before, []), first=first.tolist(), second=second.tolist(),
                order=order.tolist(), rng=states, paid_teacher=passive, executed=device.bill())
