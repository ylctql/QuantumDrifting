"""NATIVE-036. A single paid 024-style trajectory, with two independent budget axes."""
from dataclasses import dataclass
import numpy as np

from fair_accel import FastStudent, matrices, probabilities
from fair_training import transport
from shared_circuits import rng_for
from shared_scoring import teacher_for
from shared_training import BudgetEnd


@dataclass(frozen=True)
class Job:
    stage: str
    base: int
    instance: int
    replica: int
    method: str
    choice: int

    @property
    def key(self):
        return f"{self.stage}-{self.instance:02d}-{self.replica}-{self.method}-{self.choice}"


def require(ok, label):
    if not ok:
        raise ValueError(label)


class Meter:
    """Each draw owns fresh event handles, used in one table or screen/shift group."""
    def __init__(self, job, spec):
        self.spec = spec
        seed = (job.base, 1, job.instance, job.replica)
        self.target = teacher_for(*seed[:3])
        start = rng_for(*seed, 4, 1).normal(0, .2, (4, 16))
        self.model = FastStudent("shared", start, 3)
        self.streams = [rng_for(*seed, 2, i) for i in range(3)]
        self.latent, self.order, self.screen = [rng_for(*seed, i) for i in (3, 4, 5)]
        self.reads = [0, 0]
        self.handles = [0, 0]
        self.hist = np.zeros((2, spec["uses_per_event_max"] + 1), dtype=np.int64)
        self.group = None
        self.stats = [dict(proposals=0, retry=0, rejected=0, over=0, pending=0,
                           screen=0, shift=0, table=0) for _ in range(2)]
        self.kind = "shift"
        self.grid = [list(reversed(spec[k + "_grid"])) for k in ("teacher", "total")]
        self.points = []
        self.steps = 0
        self.committed = self.reads.copy()
        self.capture()

    @property
    def finished(self):
        return self.reads[0] == self.spec["teacher_cap"] or sum(self.reads) == self.spec["total_cap"]

    def histogram(self, result):
        if self.group is not None:
            s, used = self.group
            counts = np.bincount(used)
            require(len(counts) <= result.shape[1], "Event replay exceeded")
            result[s, :len(counts)] += counts
        return result

    def bill(self):
        t, s = self.reads
        hist = self.histogram(self.hist.copy())
        used = [int(row[1:].sum()) for row in hist]
        return dict(teacher=t, student=s, inverse=t+s, bell=t+s, teacher_cx=t*32,
                    student_cx=(s+t+s)*8, bell_cx=(t+s)*6, handles=self.handles.copy(),
                    used=used, replay=[t-used[0], s-used[1]],
                    hist=[{str(i): int(row[i]) for i in np.flatnonzero(row)} for row in hist],
                    detail=[a.copy() for a in self.stats])

    def capture(self):
        for i, axis in enumerate(("teacher", "total")):
            value = self.reads[0] if i == 0 else sum(self.reads)
            if self.grid[i] and value == self.grid[i][-1]:
                self.grid[i].pop()
                self.snapshot(axis, value)
        if self.finished and self.grid[0]:
            self.snapshot("end", sum(self.reads))

    def snapshot(self, axis, cap):
        self.points.append(dict(axis=axis, cap=cap, bill=self.bill(), updates=self.steps,
                                paid=self.committed.copy(), weights=self.model.weights.tolist()))

    def commit(self):
        self.steps += 1
        self.committed = self.reads.copy()
        # A boundary on the final shot includes this update, even at the hard cap.
        for p in reversed(self.points):
            if p["bill"]["bell"] != sum(self.reads):
                break
            p.update(updates=self.steps, paid=self.committed.copy(), weights=self.model.weights.tolist())

    def draw(self, side, count):
        if self.finished:
            raise BudgetEnd
        self.histogram(self.hist)
        self.handles[side] += count
        self.group = (side, np.zeros(count, dtype=np.int64))
        source = self.target if side == 0 else self.model
        return source.draw(self.streams[side], count), self.group[1]

    def read(self, side, events, indices, queries, shots, local, *, table=False):
        if self.finished:
            raise BudgetEnd
        source, used = events
        require(not local and used is self.group[1] and side == self.group[0], "Unexpected readout")
        wanted = shots * len(indices) if isinstance(shots, int) else int(shots.sum())
        kind = "table" if table else self.kind
        total = sum(self.reads)
        limits = [self.spec["total_cap"] - total]
        if self.grid[1]:
            limits.append(self.grid[1][-1] - total)
        if not side:
            limits.append(self.grid[0][-1] - self.reads[0])
        # For cut batches charge the exact row-major prefix, including repeated OT indices.
        if min(limits) <= wanted:
            req = np.broadcast_to(shots, (len(indices),))
            ends = req.cumsum()
            offset = 0
            while offset < wanted:
                total = sum(self.reads)
                count = min(wanted-offset, self.spec["total_cap"]-total)
                if self.grid[1]:
                    count = min(count, self.grid[1][-1]-total)
                if not side:
                    count = min(count, self.grid[0][-1]-self.reads[0])
                paid = np.minimum(ends, offset + count) - np.maximum(ends-req, offset)
                np.add.at(used, indices, np.maximum(0, paid))
                self.reads[side] += count
                self.stats[side][kind] += count
                offset += count
                self.capture()
                if self.finished and offset < wanted:
                    raise BudgetEnd
        else:
            self.reads[side] += wanted
            self.stats[side][kind] += wanted
            np.add.at(used, indices, shots)
        p = probabilities(queries.reshape(len(queries), -1), source.reshape(len(source), -1), indices, table, 8)
        require(np.isfinite(p).all(), "Non-finite probability")
        return self.streams[2].binomial(shots, p)


def gradient(device, method, side, readers, pair):
    spec = device.spec
    shots = spec["shots_per_sign"]
    if method in ("ot", "dot"):
        return transport(device, side, readers, pair, shots, False)
    require(method in ("qdm", "exp"), "Unknown method")
    norm = method == "qdm"
    slots = spec["slots_per_query"]
    active = np.repeat(np.arange(len(readers)), slots)
    g = np.zeros(len(readers) if norm else len(active))
    stats = device.stats[side]
    for attempt in range(spec["screen"]["attempts_per_slot_max"]):
        events = device.draw(side, len(active))
        lengths = device.screen.poisson(spec["screen"]["lambda"], len(active))
        ix = np.flatnonzero(lengths <= spec["screen"]["max"])
        over = len(active) - len(ix)
        stats["proposals"] += len(active)
        stats["retry"] += len(active) if attempt else 0
        stats["over"] += over
        stats["rejected"] += over
        stats["pending"] = len(ix)
        device.kind = "screen"
        hits = device.read(side, events, ix, readers[active[ix]], lengths[ix], False)
        keep = ix[hits == lengths[ix]]
        stats["rejected"] += len(ix)-len(keep)
        stats["pending"] = 0
        device.kind = "shift"
        if len(keep):
            rows = active[keep]
            plus, minus = [device.read(side, events, keep, v[rows], shots, False) for v in pair]
            if norm:
                np.add.at(g, rows, (plus-minus)/(shots*slots))
            else:
                g[keep] = (plus-minus)/shots
        if not norm:
            return g.reshape(-1, slots).mean(axis=1)
        if len(keep) == len(active):
            return g
        mask = np.ones(len(active), bool)
        mask[keep] = False
        active = active[mask]
    raise ValueError("512 proposals exhausted")


def train(job, spec):
    d = Meter(job, spec)
    w = d.model.weights
    m, v = np.zeros_like(w), np.zeros_like(w)
    shift = np.eye(16) * (np.pi/2)
    rate, factor = spec["rate_and_multiplier"][job.choice]
    batch = spec["queries"]
    adam = spec["adam"]
    b1, b2 = adam["beta1"], adam["beta2"]
    while not d.finished:
        if d.steps % 16 == 0:
            order = d.order.permutation(16)
        col = order[d.steps % 16]
        design = d.model.design(d.latent, batch)
        a = design @ w
        q = matrices(np.concatenate((a, a+shift[col], a-shift[col])), 3)
        args = q[:batch], (q[batch:2*batch], q[2*batch:])
        try:
            g = gradient(d, job.method, 0, *args)
            if job.method != "ot":
                g -= gradient(d, job.method, 1, *args)
        except BudgetEnd:
            require(d.finished, "Premature budget end")
            break
        grad = design.T @ g / batch
        t = d.steps//16 + 1
        m[:, col] = b1*m[:, col] + .1*grad
        v[:, col] = b2*v[:, col] + .001*grad*grad
        lr = rate*(factor if sum(d.reads) > adam["decay_after_total"] else 1.)
        w[:, col] += lr*(m[:, col]/(1-b1**t))/(np.sqrt(v[:, col]/(1-b2**t))+adam["epsilon"])
        require(np.isfinite(w[:, col]).all(), "Non-finite Adam update")
        d.commit()
    return d.points
