"""A single cumulative NATIVE-020 path. No scoring data in the training process."""
from functools import lru_cache
import numpy as np
from scipy.optimize import linear_sum_assignment

from shared_circuits import Student, rng_for, spins
from shared_scoring import teacher_for
from shared_training import BudgetEnd, Device, bell_success, screened_gradient, matching_gradient


@lru_cache(None)
def tables(n):
    z = spins(n)
    signs = np.column_stack((z, z[:, :-1]*z[:, 1:])).T
    ix = np.arange(2**n)
    return signs, np.bitwise_xor.outer(ix, ix)


def layer(a, n):
    # The RX product depends on row xor column. Form one row, then gather.
    signs, xor = tables(n)
    angles = a[:, :n] * .5
    c, s = np.cos(angles), -1j*np.sin(angles)
    row = np.stack((c[:, 0], s[:, 0]), axis=1)
    for j in range(1, n):
        out = np.empty((len(a), 2*row.shape[1]), complex)
        out[:, ::2] = row*c[:, j:j+1]
        out[:, 1::2] = row*s[:, j:j+1]
        row = out
    phase = np.exp(-.5j*(a[:, n:] @ signs))
    return phase[:, :, None] * np.take(row, xor, axis=1)


def matrices(a, n):
    half = a.shape[1]//2
    return layer(a[:, half:], n) @ layer(a[:, :half], n)


class Shared(Student):
    def draw(self, rng, size):
        return matrices(self.design(rng, size) @ self.weights, self.n)


class ExchangeBlocks:
    """Pack nonzero sectors internally; the learner still sees only Bell bits."""
    def __init__(self, teacher):
        self.teacher = teacher
        self.family, self.n = teacher.family, teacher.n
        self.indices = np.concatenate([(idx[:, None]*teacher.d+idx).ravel() for idx, _ in teacher.blocks])

    def pack(self, queries):
        return np.take(queries.reshape(len(queries), -1), self.indices, axis=1)

    def draw(self, rng, size):
        teacher = self.teacher
        diag = rng.uniform(-teacher.width, teacher.width, (size, teacher.n)) @ spins(teacher.n).T / 2
        out = np.empty((size, len(self.indices)), complex)
        offset = 0
        for idx, core in teacher.blocks:
            width = len(idx)**2
            if width == 1:
                block = np.exp(-1j*teacher.duration*(core[0, 0]+diag[:, idx]))
            else:
                vals, vecs = np.linalg.eigh(core + diag[:, idx, None]*np.eye(len(idx)))
                block = (vecs*np.exp(-1j*teacher.duration*vals)[:, None, :]) @ vecs.transpose(0, 2, 1)
            out[:, offset:offset+width] = block.reshape(size, width)
            offset += width
        return out


class Meter(Device):
    def bill(self):
        b = Device.bill(self)
        n = self._student.n
        cx = {"bank": 16*(n-1), "pauli": 0, "phase": 0, "control": 16*(n-1),
              "mixed": 2, "exchange": None}[self._teacher.family]
        b.update(teacher_cx=None if cx is None else cx*b["teacher"], bell_cx=2*n*b["inverse"],
                 student_cx=4*(n-1)*(b["student"]+b["inverse"]))
        return b

    def read(self, side, events, indices, queries, shots, local, *, table=False):
        # Fast path for a fully paid batch. OT indices may repeat.
        demand = shots*len(indices) if isinstance(shots, int) else int(shots.sum())
        remaining = self.limit-sum(self.reads)
        if demand > remaining:
            requested = np.broadcast_to(shots, (len(indices),))
            shots = np.clip(remaining-(requested.cumsum()-requested), 0, requested)
        mats, used = events
        self.reads[side] += min(demand, remaining)
        if not side:
            np.add.at(used, indices, shots)
            self.peak = max(self.peak, int(used.max(initial=0)))
            if self.peak > 128:
                raise ValueError("Replay exceeded 128")
        if demand > remaining:
            # No bit of the interrupted call can affect this model or its saved RNG.
            raise BudgetEnd
        if table:
            # Full OT table, row-major. Avoid materializing both repeated inputs.
            m = len(queries)
            overlap = queries.reshape(m, -1).conj() @ mats.reshape(m, -1).T
            p = np.clip(abs(overlap.ravel() / (2**self._student.n))**2, 0, 1)
        elif mats.ndim == 2:
            overlap = np.einsum("bi,bi->b", queries.conj(), mats[indices])
            p = np.clip(abs(overlap / (2**self._student.n))**2, 0, 1)
        else:
            p = bell_success(queries, mats[indices], local)
        return self._streams[2].binomial(shots, p)


def global_match(device, readers, pair, shots):
    m = len(readers)
    events = device.draw(0, m)
    scores = device.read(0, events, np.tile(np.arange(m), m), readers, shots, False, table=True)
    _, match = linear_sum_assignment(-scores.reshape(m, m))
    high, low = [device.read(0, events, match, q, shots, False) for q in pair]
    return (high-low)/(2*shots)


def advance(job, cap, prev=None):
    """Resume at the last complete update. Replay only the uncommitted tail."""
    seed = (job.base, job.cell, job.instance, job.replica)
    teacher = teacher_for(*seed[:3])
    n, k = teacher.n, job.k
    width = 2*(3*n-1)
    rate, local, batch = job.config
    shots = 32//batch
    packed = teacher.family == "exchange" and not local
    if packed:
        teacher = ExchangeBlocks(teacher)
    start = rng_for(*seed, k, 1).normal(0, .2, (k, width))
    model = Shared("shared", start, n)
    device = Meter(teacher, model, (*seed, 2), cap)
    latent, perm, screen = [rng_for(*seed, i) for i in (3, 4, 5)]
    streams = [*device._streams, latent, perm, screen]
    if prev is None:
        steps = 0
        order = np.arange(width)
        first, second = np.zeros_like(start), np.zeros_like(start)
    else:
        if prev["executed"]["inverse"] >= cap:
            raise ValueError("Non-increasing continuation")
        steps = prev["updates"]
        order = np.array(prev["order"])
        model.weights, first, second = [np.array(prev[name]) for name in ("weights", "first", "second")]
        for rng, state in zip(streams, prev["rng"], strict=True):
            rng.bit_generator.state = state
        b = prev["paid"]
        device.reads = [b["teacher"], b["student"]]
        device.opened = b["handles"].copy()
        device.peak, device.rejections = b["max_replay"], b["rejected"]

    shifts = np.eye(width)*(.5*np.pi)
    while True:
        before = device.bill()
        rng_states = [r.bit_generator.state for r in streams]
        if before["inverse"] == cap:
            break
        # Do not commit the permutation of an unfinished epoch.
        new_order = perm.permutation(width) if steps % width == 0 else order
        col = new_order[steps % width]
        design = model.design(latent, batch)
        a = design @ model.weights
        query = matrices(np.concatenate((a, a+shifts[col], a-shifts[col])), n)
        source = teacher.pack(query) if packed else query
        readers, pair = source[:batch], (source[batch:2*batch], source[2*batch:])
        try:
            if job.rule == "qdm":
                student_pair = (query[batch:2*batch], query[2*batch:])
                grad = (screened_gradient(device, 0, readers, pair, shots, local, screen)
                        - screened_gradient(device, 1, query[:batch], student_pair, shots, local, screen))
            elif not local:
                grad = global_match(device, readers, pair, shots)
            else:
                grad = matching_gradient(device, readers, pair, shots, local)
        except BudgetEnd:
            break
        order = new_order
        g = design.T @ grad / batch
        t = steps//width + 1
        first[:, col] = .9*first[:, col] + .1*g
        second[:, col] = .999*second[:, col] + .001*g*g
        model.weights[:, col] += rate*(first[:, col]/(1-.9**t))/(np.sqrt(second[:, col]/(1-.999**t))+1e-8)
        steps += 1
    return dict(updates=steps, weights=model.weights.tolist(), first=first.tolist(), second=second.tolist(),
                order=order.tolist(), rng=rng_states, paid=before, executed=device.bill())
