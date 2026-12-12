"""Fixed independent grading panels. Only the parent process owns CUDA."""
from functools import lru_cache
import sys

import shared_comparison as old
import numpy as np
from scipy.stats import t
from shared_circuits import CELLS, circuits, features, rng_for
from shared_scoring import teacher_for
from budget_path import tables


def backend(request):
    if request == "cpu":
        return "cpu"
    try:
        import torch
        if torch.cuda.is_available():
            free, _ = torch.cuda.mem_get_info()
            if free >= 3*2**30:
                torch.empty((8, 8), dtype=torch.complex128, device="cuda")
                return "cuda"
            raise RuntimeError("CUDA free memory below 3 GiB")
        raise RuntimeError("CUDA unavailable")
    except (ImportError, RuntimeError, OSError) as exc:
        if request == "cuda":
            raise
        print(f"CPU scoring ({exc})", file=sys.stderr, flush=True)
        return "cpu"


class Panels:
    def __init__(self, mode, tag):
        self.tag = tag
        self.torch = None
        if mode == "cuda":
            import torch
            self.torch = torch

    def upload(self, x):
        return self.torch.as_tensor(x, device="cuda") if self.torch else x

    @lru_cache(None)
    def geometry(self, n):
        return tuple(self.upload(v) for v in tables(n))

    def student(self, design, weights, n):
        if self.torch is None:
            return circuits(design @ weights, n)
        torch = self.torch
        signs, xor = self.geometry(n)
        a = (design @ weights).view(len(design)*2, -1)
        theta = a[:, :n]*.5
        c, s = theta.cos(), -1j*theta.sin()
        row = torch.stack((c[:, 0], s[:, 0]), dim=1)
        for j in range(1, n):
            row = torch.stack((row*c[:, j:j+1], row*s[:, j:j+1]), dim=2).flatten(1)
        phase = (-.5j*(a[:, n:] @ signs.double())).exp()
        layers = row[:, xor]*phase[:, :, None]
        return layers[1::2] @ layers[::2]

    def distance(self, a, b, columns=None):
        x, y = a.reshape(len(a), -1), b.reshape(len(b), -1)
        if columns is not None:
            x, y = x[:, columns], y[:, columns]
        d = 1 - abs((x.conj() @ y.T)/a.shape[1])**2
        return d.clamp_(0, 1).sqrt_() if self.torch else np.sqrt(np.clip(d, 0, 1))

    def within(self, a, columns=None):
        d = self.distance(a, a, columns)
        return (d.sum()-d.trace())/(len(a)*(len(a)-1))

    @lru_cache(None)
    def target(self, base, cell, instance, panel, size):
        teacher = teacher_for(base, cell, instance)
        rng = rng_for(base, cell, instance, 8, self.tag, panel)
        a = self.upload(teacher.draw(rng, size))
        # In the exchange task each teacher is exactly block diagonal. Skip
        # structural zeros only in inner products with that teacher panel.
        columns = None
        if teacher.family == "exchange":
            support = np.zeros((teacher.d, teacher.d), dtype=bool)
            for idx, _ in teacher.blocks:
                support[np.ix_(idx, idx)] = True
            columns = self.upload(np.flatnonzero(support))
        return a, self.within(a, columns), columns

    @lru_cache(None)
    def design(self, base, cell, instance, replica, k, panel, size):
        rng = rng_for(base, cell, instance, replica, 9, self.tag, panel)
        return self.upload(features(rng.random((size, 3)), k))

    def score(self, job, weights, spread):
        ids = (job.base, job.cell, job.instance)
        w = self.upload(np.asarray(weights))
        out = []
        for panel in (0, 1):
            a, within, columns = self.target(*ids, panel, job.panel)
            z = self.design(*ids, job.replica, job.k, panel, job.panel)
            b = self.student(z, w, CELLS[job.cell][1])
            out.append((2*self.distance(a, b, columns).mean()-within-self.within(b))/spread)
        if self.torch:
            return self.torch.stack(out).tolist()
        return [float(x) for x in out]


FAMILIES = [f for f, _ in CELLS]
WEIGHTS = np.array([1/(len(set(FAMILIES))*FAMILIES.count(f)) for f in FAMILIES])


def aggregate(spec, jobs, rows, cap):
    """Reduce replicas within each teacher before computing paired uncertainty."""
    size = spec["teachers"]
    cube = np.full((len(CELLS), size, spec["replicas"], 2, 2), np.nan)
    cost = {}
    for j in jobs:
        row = rows[j.key]
        cube[j.cell, j.instance, j.replica, spec["capacities"].index(j.k),
             spec["rules"].index(j.rule)] = np.mean(row["scores"])
        group = cost.setdefault(j.rule, dict(teacher=0, student=0, used=0, updates=0, rejected=0))
        for tag in ("teacher", "student", "rejected"):
            group[tag] += row["executed"][tag]
        group["used"] += row["paid"]["inverse"]
        group["updates"] += row["updates"]
    if not np.isfinite(cube).all() or len(rows) != cube.size:
        raise ValueError("Missing or non-finite paired scores")
    means = cube.mean(axis=2)
    critical = t.ppf(.975, size-1)

    def pair(x, weights):
        by_cell = x.mean(axis=1)
        q, o = weights @ by_cell
        se = np.sqrt((weights**2) @ (x[:, :, 0]-x[:, :, 1]).var(axis=1, ddof=1)/size)
        return dict(qdm=float(q), ot=float(o), gap=float(q-o),
                    low=float(q-o-critical*se), high=float(q-o+critical*se))

    combined = means.mean(axis=2)
    names = [f"{f}-{n}q" for f, n in CELLS]
    return dict(cap=cap, cost=cost, suite=pair(combined, WEIGHTS),
                capacity={str(k):pair(means[:, :, i], WEIGHTS) for i, k in enumerate(spec["capacities"])},
                cells={name:pair(combined, w) for name, w in zip(names, np.eye(len(CELLS)))},
                families={f:pair(combined, np.array([float(g == f) for g in FAMILIES])/FAMILIES.count(f))
                          for f in dict.fromkeys(FAMILIES)})


def plateau(history, policy):
    current = history[-1]
    if current["cap"] < policy["from"]:
        return dict(streak=0, stop=False, eligible=False)
    half = next(p for p in history if 2*p["cap"] == current["cap"])
    refs = [history[-2], half]

    def change(group, keys, fields):
        return max(abs((current[group][k] if k else current[group])[f]
                       - (ref[group][k] if k else ref[group])[f])
                   for ref in refs for k in keys for f in fields)

    rules = ("qdm", "ot")
    tests = dict(suite=change("suite", [None], rules), gap=change("suite", [None], ["gap"]),
                 by_capacity=change("capacity", current["capacity"], rules),
                 by_cell=change("cells", current["cells"], rules))
    flat = all(v <= policy[k] for k, v in tests.items())
    streak = history[-2]["plateau"]["streak"]+1 if flat else 0
    return dict(streak=streak, stop=streak >= policy["consecutive"], eligible=True, changes=tests)


def verdict(history):
    gaps = [p["suite"]["gap"] for p in history]
    crossed = any(x > 0 and y < 0 for i, x in enumerate(gaps) for y in gaps[i+1:])
    return bool(crossed and len(gaps) >= 2 and max(gaps[-2:]) < 0)
