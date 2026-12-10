"""Finite Bell-source interfaces and auditable resource accounting for stage 1."""
import gzip
import json
import struct
from collections import Counter

import numpy as np

from projected_source import D, TRAIN, VALID, features, measure, meter, reconstruct, target


class BudgetEnd(Exception):
    """The current, incomplete optimization step must not be applied."""


class Audit:
    """A length-prefixed header plus uint16(slot), uint8(label), uint8(result) per launch."""
    dtype = np.dtype([("slot", "<u2"), ("label", "u1"), ("value", "u1")])
    unused = 65535

    def __init__(self, stream):
        self.stream = stream
        self.starts = 0
        self.counts = Counter()
        self.step = 0

    def record(self, control, op, labels, slots, values, requests=None, gates=None, tickets=None):
        n = len(labels)
        header = dict(first=self.starts, count=n, control=int(control), step=self.step, op=op)
        if requests is not None:
            header["requests"] = np.asarray(requests, dtype=int).tolist()
        if gates is not None:
            header["gates_by_query"] = np.asarray(gates, dtype=int).tolist()
        if tickets is not None:
            header["query_candidate"] = tickets.tolist()
        if self.stream is not None:
            raw = json.dumps(header, separators=(",", ":")).encode("ascii")
            self.stream.write(struct.pack("<I", len(raw)) + raw)
            rows = np.empty(n, dtype=self.dtype)
            rows["slot"], rows["label"], rows["value"] = slots, labels, values
            self.stream.write(rows.tobytes())
        self.starts += n
        self.counts[op] += n
        self.counts["unmatched"] += int(np.count_nonzero(np.asarray(slots) == self.unused))


def audit_read(path):
    counts = Counter()
    total = 0
    with gzip.open(path, "rb") as stream:
        while prefix := stream.read(4):
            size, = struct.unpack("<I", prefix)
            header = json.loads(stream.read(size))
            if header["first"] != total:
                raise ValueError(f"Non-contiguous events in {path}")
            n = header["count"]
            raw = stream.read(n * Audit.dtype.itemsize)
            rows = np.frombuffer(raw, dtype=Audit.dtype)
            if len(rows) != n or np.any(rows["label"] >= D):
                raise ValueError(f"Invalid events in {path}")
            miss = rows["slot"] == Audit.unused
            if np.any((rows["value"] == 255) != miss):
                raise ValueError(f"Invalid measurement/discard in {path}")
            if "requests" in header:
                wanted = np.asarray(header["requests"])[rows["slot"][~miss]]
                if np.any((wanted >= 0) & (wanted != rows["label"][~miss])):
                    raise ValueError(f"Wrong replay label in {path}")
            counts["unmatched"] += int(miss.sum())
            counts[header["op"]] += n
            total += n
    return total, counts


def controls(seed, pairs):
    """Source-private affine calibration. Public controls go to the generator."""
    hidden = np.random.default_rng([seed, 31])
    scale = hidden.uniform(.72, 1.16, 2)
    offset = hidden.uniform(-.3, .3, 2)
    rows = np.random.default_rng([seed, 32]).uniform(-1, 1, (pairs + 4, 2))
    conditions, prepared = [], []
    for pair in rows:
        for basis in (0, 1):
            conditions.append([*pair, 2*basis-1])
            prepared.append(target(np.tanh(pair*scale+offset), basis))
    return np.asarray(conditions), np.asarray(prepared)


class Source:
    def __init__(self, states, access, rng, audit, cap):
        self._states = states
        self.access, self.rng, self.audit, self.cap = access, rng, audit, cap

    def query(self, control, probes, wanted, op, gates, tickets):
        """Fresh labels are assigned before the outcome; replay slots share a FIFO per label."""
        n = len(wanted)
        if not n:
            return np.empty(0, int), np.empty(0, float)
        # 'wanted' is either entirely fresh (-1) or entirely fixed. Filtering
        # unmatched labels into fresh slots would bias the proposed ensemble.
        fresh = np.all(wanted == -1)
        if not fresh and np.any(wanted < 0):
            raise ValueError("Mixed fresh and replay requests")
        left = self.cap - self.audit.starts
        if left <= 0:
            raise BudgetEnd("target")
        if fresh or self.access == "addressed":
            used = min(left, n)
            labels = self.rng.integers(D, size=used) if fresh else wanted[:used]
            slots = np.arange(used)
        else:
            pending = [list(np.flatnonzero(wanted == b)[::-1]) for b in range(D)]
            chunks, assigned = [], []
            remaining = n
            while remaining and left:
                draw = self.rng.integers(D, size=min(left, max(8, remaining)))
                hits = np.full(len(draw), Audit.unused, dtype=int)
                for i, b in enumerate(draw):
                    if pending[b]:
                        hits[i] = pending[b].pop()
                        remaining -= 1
                        if not remaining:
                            draw, hits = draw[:i+1], hits[:i+1]
                            break
                chunks.append(draw)
                assigned.append(hits)
                left -= len(draw)
            labels, slots = np.concatenate(chunks), np.concatenate(assigned)
        keep = slots != Audit.unused
        idx = slots[keep]
        probabilities = np.abs(np.sum(probes[idx].conj()*self._states[control, labels[keep]], axis=1))**2
        outcomes = np.full(len(labels), 255, dtype=np.uint8)
        outcomes[keep] = self.rng.random(len(idx)) < np.clip(probabilities, 0, 1)
        self.audit.record(control, op, labels, slots, outcomes, wanted, gates, tickets)
        if len(idx) < n:
            raise BudgetEnd("target")
        order = np.argsort(idx)
        return labels[keep][order], outcomes[keep][order].astype(float)


class Meter:
    def __init__(self, cap):
        self.cap = cap
        self.count = Counter()

    def quota(self, n, *types):
        return min([n] + [self.cap - self.count[t] for t in types])

    def add(self, n, *types):
        if n > self.quota(n, *types):
            raise ValueError("Invalid charge")
        for t in types:
            self.count[t] += n


def sample_bank(states, access, cap, rng, audit):
    """One source activation supplies one label and one destructive Pauli outcome."""
    ncond = len(states)
    records = []
    for c, group in enumerate(states):
        counts = np.zeros((2, len(TRAIN), D, D), dtype=np.int64)
        probs = np.abs(group[None] @ meter(TRAIN, False)[1])**2
        for j, setting in enumerate(TRAIN):
            cell = c*len(TRAIN)+j
            n = cap//(ncond*len(TRAIN)) + int(cell < cap % (ncond*len(TRAIN)))
            labels = (rng.integers(D, size=n) if access == "random" else
                      (rng.integers(D) + np.arange(n)) % D)
            # Alternate complete cycles between halves for balanced addressed data.
            halves = (np.arange(n)//D) % 2 if access == "addressed" else np.arange(n) % 2
            cdf = np.cumsum(probs[j], axis=-1)
            val = (rng.random((n, 1)) > cdf[labels, :-1]).sum(1)
            np.add.at(counts, (halves, j, labels, val), 1)
            audit.record(c, "pauli-"+setting, labels, np.zeros(n, int), val)
        words, _, weights = meter(TRAIN, False)
        hits = np.einsum("hsba,ksa->hbk", counts, weights)
        sizes = np.einsum("hsb,ks->hbk", counts.sum(-1), np.abs(weights[:, :, 0]))
        fitted = hits.sum(0) / np.maximum(sizes.sum(0), 1)
        basis = reconstruct(fitted, words)
        u, _, vh = np.linalg.svd(basis, full_matrices=False)
        # Cross halves use distinct copies. With absent labels use the observable
        # only over labels observed in both halves and record that coverage.
        present = np.all(sizes > 0, axis=0)
        cross = (hits[0]/np.maximum(sizes[0], 1))*(hits[1]/np.maximum(sizes[1], 1))
        moment = (cross*present).sum(0) / np.maximum(present.sum(0), 1)
        records.append((u @ vh, moment, present.mean(0)))
    return tuple(np.stack(column) for column in zip(*records))


def score(model_states, scoring_states):
    actual = np.stack([(features(x, VALID)**2).mean(0) for x in model_states])
    desired = np.stack([(features(x, VALID)**2).mean(0) for x in scoring_states])
    return float(np.mean((actual-desired)**2)**.5)


def scoring_noise(states, seed, shots=1024):
    sq = []
    for i, group in enumerate(states):
        rng = np.random.default_rng([seed, 913, i])
        _, _, cross, _ = measure(group, VALID, shots, rng, full_only=True)
        sq.extend((cross.diagonal()-(features(group, VALID)**2).mean(0))**2)
    return float(np.mean(sq)**.5)

