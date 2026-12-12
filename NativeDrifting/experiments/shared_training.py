"""Finite-copy Bell readouts, frozen-field updates and paid checkpoints."""
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from shared_circuits import Student, circuits, rng_for


def bell_success(query, source, local):
    """Local readout chooses one Bell pair uniformly and records its success bit."""
    dim = query.shape[-1]
    if not local:
        return np.clip(abs(np.einsum("bij,bij->b", query.conj(), source)/dim)**2, 0, 1)
    rel = query.conj().transpose(0, 2, 1) @ source
    prob = np.zeros(len(rel))
    n = dim.bit_length()-1
    for site in range(n):
        kept = np.flatnonzero((np.arange(dim) & (1 << site)) == 0)
        other = kept | (1 << site)
        reduced = rel[:, kept[:, None], kept] + rel[:, other[:, None], other]
        prob += np.einsum("bij,bij->b", reduced.conj(), reduced).real
    return np.clip(prob / (2*dim*n), 0, 1)


class BudgetEnd(Exception):
    pass


class Device:
    def __init__(self, teacher, student, seed, limit):
        self._teacher, self._student = teacher, student
        self._streams = [rng_for(*seed, i) for i in range(3)]
        self.limit = limit
        self.reads = [0, 0]
        self.opened = [0, 0]
        self.peak = 0
        self.rejections = 0

    def draw(self, side, count):
        self.opened[side] += count
        source = self._student if side else self._teacher
        return source.draw(self._streams[side], count), np.zeros(count, int)

    def read(self, side, events, indices, queries, shots, local):
        matrices, used = events
        demand = np.broadcast_to(shots, (len(indices),))
        total = int(demand.sum())
        available = 4*self.limit - sum(self.reads)
        if not side:
            available = min(available, self.limit - self.reads[0])
        paid = min(total, available)
        counts = np.minimum(demand, np.maximum(0, paid - (np.cumsum(demand)-demand)))
        np.add.at(used, indices, counts)
        peak = int(used.max(initial=0))
        if not side:
            self.peak = max(self.peak, peak)
            if peak > 128:
                raise ValueError("Teacher replay allowance exceeded")
        self.reads[side] += paid
        if paid < total:
            raise BudgetEnd
        p = bell_success(queries, matrices[indices], local)
        return self._streams[2].binomial(demand, p)

    def bill(self):
        p, q = self.reads
        return dict(teacher=p, student=q, inverse=p+q, handles=self.opened.copy(),
                    max_replay=self.peak, rejected=self.rejections)


def screened_gradient(device, side, readers, shifted, shots, local, rng):
    batch = len(readers)
    active = np.repeat(np.arange(batch), shots)
    gradient = np.zeros(batch)
    while len(active):
        events = device.draw(side, len(active))
        repeats = rng.poisson(2, len(active))
        indices = np.flatnonzero(repeats + 2*shots <= 128)
        passed = device.read(side, events, indices, readers[active[indices]], repeats[indices], local)
        accepted = indices[passed == repeats[indices]]
        rows = active[accepted]
        if len(rows):
            high, low = [device.read(side, events, accepted, v[rows], shots, local) for v in shifted]
            # Poisson rate 2 times the parameter-shift factor 1/2.
            np.add.at(gradient, rows, (high-low)/shots**2)
        keep = np.ones(len(active), bool)
        keep[accepted] = False
        active = active[keep]
        device.rejections += len(active)
    return gradient


def matching_gradient(device, readers, shifted, shots, local):
    batch = len(readers)
    events = device.draw(0, batch)
    cols = np.tile(np.arange(batch), batch)
    measured = device.read(0, events, cols, np.repeat(readers, batch, axis=0), shots, local)
    _, match = linear_sum_assignment(-measured.reshape(batch, batch))
    high, low = [device.read(0, events, match, v, shots, local) for v in shifted]
    return (high-low)/(2*shots)


def train(teacher, architecture, rule, k, cfg, seed, budgets):
    rate, local, batch = cfg
    shots = 32//batch
    n = teacher.n
    width = 2*(3*n-1)
    initial = rng_for(*seed, k, 1).normal(0, .2, (k, width))
    model = Student(architecture, initial, n)
    device = Device(teacher, model, (*seed, 2), budgets[-1])
    latent_rng, order_rng, screen_rng = [rng_for(*seed, i) for i in (3, 4, 5)]
    first, second = np.zeros_like(initial), np.zeros_like(initial)
    curve, steps = [], 0
    tick = perf_counter()
    def record(before):
        curve.append(dict(budget=budgets[len(curve)], paid=before, updates=steps,
                          weights=model.weights.tolist()))
    while len(curve) < len(budgets):
        before = device.bill()
        if steps % width == 0:
            order = order_rng.permutation(width)
        col = order[steps % width]
        design = model.design(latent_rng, batch)
        angles = design @ model.weights
        readers = circuits(angles, n)
        shift = np.zeros(width)
        shift[col] = np.pi/2
        shifted = [circuits(angles + shift, n), circuits(angles - shift, n)]
        try:
            if rule == "qdm":
                g = (screened_gradient(device, 0, readers, shifted, shots, local, screen_rng)
                     - screened_gradient(device, 1, readers, shifted, shots, local, screen_rng))
            else:
                g = matching_gradient(device, readers, shifted, shots, local)
        except BudgetEnd:
            while len(curve) < len(budgets):
                record(before)
            break
        p, q = device.reads
        while len(curve) < len(budgets) and (p > budgets[len(curve)] or p+q > 4*budgets[len(curve)]):
            record(before)
        g = design.T @ g / batch
        t = steps//width + 1
        first[:, col] = .9*first[:, col] + .1*g
        second[:, col] = .999*second[:, col] + .001*g*g
        model.weights[:, col] += rate*(first[:, col]/(1-.9**t))/(np.sqrt(second[:, col]/(1-.999**t))+1e-8)
        steps += 1
        if p == budgets[-1] or p+q == 4*budgets[-1]:
            while len(curve) < len(budgets):
                record(device.bill())
    return curve, device.bill(), perf_counter()-tick
