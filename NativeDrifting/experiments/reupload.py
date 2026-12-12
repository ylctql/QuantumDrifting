"""NATIVE-015. A replayable RY/V1/RZ/V2 generator with shared gate angles."""
import numpy as np

from shared_circuits import layer, rng_for, spins
from shared_scoring import fidelity, off_diagonal, spread, target_panel
from shared_training import BudgetEnd, Device, screened_gradient


class Reupload:
    def __init__(self, n, theta, scale):
        self.n = n
        self.theta = np.asarray(theta, dtype=float).copy()
        self.scale = scale

    def encode(self, rng, count):
        x = (2 * rng.random((count, 3))[:, :self.n] - 1) * self.scale
        ry = np.ones((count, 1, 1))
        for a in x.T:
            c, s = np.cos(a/2), np.sin(a/2)
            gate = np.stack((c, -s, s, c), axis=1).reshape(count, 2, 2)
            ry = (ry[:, :, None, :, None] * gate[:, None, :, None, :]).reshape(count, 2*ry.shape[1], -1)
        rz = np.exp(-.5j * (x @ spins(self.n).T))
        return ry, rz

    def evaluate(self, encoded, theta):
        ry, rz = encoded
        a, b = np.split(theta[None, :], 2, axis=1)
        return layer(b, self.n) @ (rz[:, :, None] * layer(a, self.n)) @ ry

    def draw(self, rng, size):
        return self.evaluate(self.encode(rng, size), self.theta)


class TotalDevice(Device):
    """Charge the final partial call, but do not use an incomplete update."""
    def read(self, side, events, indices, queries, shots, local):
        remaining = self.limit - sum(self.reads)
        demand = np.broadcast_to(shots, (len(indices),))
        if demand.sum() <= remaining:
            return super().read(side, events, indices, queries, shots, local)
        partial = np.clip(remaining - (demand.cumsum() - demand), 0, demand)
        super().read(side, events, indices, queries, partial, local)
        raise BudgetEnd

    def bill(self):
        b = super().bill()
        n = self._student.n
        b["teacher_cx"] = 16*(n-1)*b["teacher"]  # phase or eight-layer Ising only
        b["bell_cx"] = 2*n*b["inverse"]
        b["student_cx"] = 4*(n-1)*(b["student"] + b["inverse"])
        b["encoding_gates"] = 2*n*(b["student"] + b["inverse"])
        return b


def train(teacher, seed, config, scale, cuts):
    """All requested cutoffs are passive observations of one paid stream."""
    rate, local, batch = config
    shots = 32 // batch
    width = 2 * (3*teacher.n - 1)
    init = rng_for(*seed, 4, 1).normal(0, .2, width)
    model = Reupload(teacher.n, init, scale)
    pending = sorted(set(cuts), reverse=True)
    device = TotalDevice(teacher, model, (*seed, 2), pending[0])
    latent, order_rng, screen = [rng_for(*seed, i) for i in (3, 4, 5)]
    first, second = np.zeros(width), np.zeros(width)
    curve, steps = {}, 0

    def snapshot(bill):
        curve[str(pending.pop())] = dict(paid=bill, updates=steps, theta=model.theta.tolist())

    while pending:
        before = device.bill()
        if steps % width == 0:
            order = order_rng.permutation(width)
        col = order[steps % width]
        encoded = model.encode(latent, batch)
        readers = model.evaluate(encoded, model.theta)
        shift = np.zeros(width)
        shift[col] = np.pi/2
        shifted = [model.evaluate(encoded, model.theta + sign*shift) for sign in (1, -1)]
        try:
            g = (screened_gradient(device, 0, readers, shifted, shots, local, screen)
                 - screened_gradient(device, 1, readers, shifted, shots, local, screen)).mean()
        except BudgetEnd:
            while pending:
                snapshot(before)
            break
        used = sum(device.reads)
        while pending and pending[-1] < used:
            snapshot(before)
        t = steps//width + 1
        first[col] = .9*first[col] + .1*g
        second[col] = .999*second[col] + .001*g*g
        model.theta[col] += rate*(first[col]/(1-.9**t))/(np.sqrt(second[col]/(1-.999**t))+1e-8)
        steps += 1
        if pending and pending[-1] == used:
            snapshot(device.bill())
    return dict(initial=init.tolist(), curve=curve, executed=device.bill())


def energy(seed, cap, size, student):
    """Only NATIVE-014's primary score, using its exact event streams and denominator."""
    base, cell, instance, replica = seed
    norm = spread(base, cell, instance)
    scores = []
    for panel in range(2):
        p, dpp, _, _ = target_panel(base, cell, instance, cap, panel, size)
        q = student.draw(rng_for(*seed, 9, cap, panel), size)
        dpq = np.sqrt(1-fidelity(p, q)).mean()
        dqq = off_diagonal(np.sqrt(1-fidelity(q, q)))
        scores.append(float((2*dpq - dpp - dqq)/norm))
    return scores
