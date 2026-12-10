"""Effective controlled-phase gate, common pulse library, and budgeted local search."""
from itertools import product

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import minimize


DURATION = 48.0  # ns. Frequencies below are cycles/ns (GHz).
N_KNOTS = 5
ANGLES = (0.5 * np.pi, 0.75 * np.pi, np.pi)
RANGES = np.array([[0.22, 0.32], [0.020, 0.034], [0.93, 1.07]])
INFIDELITY_LIMIT = 0.0025
LEAKAGE_LIMIT = 0.005  # conditional on initially occupying |11>
SEARCH_SLICES = 64
AUDIT_SLICES = (256, 512)
SEARCH_ORDER, AUDIT_ORDER = 2, 6
OFFLINE_CALLS, ONLINE_CALLS, STARTS, PROBE = 200, 128, 4, 12


def reference_grid():
    return np.array(list(product(*(np.linspace(lo, hi, count)
                                  for (lo, hi), count in zip(RANGES, (3, 3, 2))))))


def calibrations(seed, count):
    return np.random.default_rng(seed).uniform(RANGES[:, 0], RANGES[:, 1], (count, 3))


class Simulator:
    def __init__(self, calibration, angle, slices, order):
        self.angle = angle
        self.dt = DURATION / slices
        idle, coupling, gain = calibration
        time = (np.arange(slices) + 0.5) / slices
        knots = np.linspace(0, 1, N_KNOTS + 2)
        basis = np.maximum(0, 1 - np.abs(time[:, None] - knots[None, 1:-1]) * (N_KNOTS + 1))
        self.control = 0.36 * gain * basis
        nodes, weights = leggauss(order)
        offsets, scales = np.meshgrid(nodes, nodes, indexing="ij")
        self.idle = idle + 0.003 * offsets.reshape(-1, 1)
        self.exchange = coupling * (1 + 0.03 * scales.reshape(-1, 1)) * np.sin(np.pi * time)**2
        self.weights = np.outer(weights, weights).ravel() / 4
        self.calls = 0

    def segments(self, pulse):
        detuning = self.idle - self.control @ pulse
        gap = np.hypot(detuning, 2 * self.exchange)
        phase = np.pi * self.dt * detuning
        a = np.pi * self.dt * gap
        c = np.cos(a)
        s = 1j * np.pi * self.dt * np.sinc(a / np.pi)
        factor = np.exp(-1j * phase)
        matrices = np.empty((*gap.shape, 2, 2), dtype=complex)
        matrices[..., 0, 0] = factor * (c + s * detuning)
        matrices[..., 1, 1] = factor * (c - s * detuning)
        matrices[..., 0, 1] = matrices[..., 1, 0] = -factor * s * 2 * self.exchange
        return matrices

    def metrics(self, pulse):
        self.calls += 1
        matrices = self.segments(pulse)
        # All configured meshes are powers of two. Later time acts on the left.
        while matrices.shape[1] > 1:
            matrices = matrices[:, 1::2] @ matrices[:, ::2]
        a = matrices[:, 0, 0, 0]
        leakage = np.abs(matrices[:, 0, 1, 0])**2
        fidelity = (3 + np.abs(a)**2 + np.abs(3 + np.exp(-1j * self.angle) * a)**2) / 20
        return np.array([self.weights @ (1 - fidelity), self.weights @ leakage])

    def loss(self, pulse):
        return float(max(self.metrics(pulse) / (INFIDELITY_LIMIT, LEAKAGE_LIMIT)))


def search(simulator, start, budget, history=()):
    """Resume a short simplex run by replaying its exact prefix with zero physics calls."""
    history_length = len(history)
    records = []

    def objective(x):
        i = len(records)
        if i < history_length:
            previous_x, value = history[i]
            if not np.array_equal(x, previous_x):
                raise RuntimeError("Simplex replay diverged")
        else:
            value = simulator.loss(x)
        records.append((x.copy(), value))
        return value

    simplex = np.tile(start, (len(start) + 1, 1))
    for j, value in enumerate(start):
        simplex[j + 1, j] += 0.075 if value <= 0.5 else -0.075
    minimize(objective, start, method="Nelder-Mead", bounds=[(0, 1)] * len(start),
             options=dict(maxfev=budget, initial_simplex=simplex, adaptive=True,
                          xatol=0.0, fatol=0.0))
    if len(records) != budget:
        raise RuntimeError(f"Search stopped after {len(records)} of {budget} evaluations")
    return records


def best(records):
    return min(records, key=lambda row: row[1])


def train_anchor(calibration, angle_index, anchor_index):
    simulator = Simulator(calibration, ANGLES[angle_index], SEARCH_SLICES, SEARCH_ORDER)
    rng = np.random.default_rng([88017, angle_index, anchor_index])
    starts = [np.array([0.25, 0.6, 0.75, 0.6, 0.25]), *rng.uniform(.12, .95, (3, N_KNOTS))]
    solutions = []
    for start in starts:
        x, score = best(search(simulator, start, OFFLINE_CALLS))
        solutions.append(dict(pulse=x.tolist(), score=score))
    assert simulator.calls == STARTS * OFFLINE_CALLS
    return dict(index=anchor_index, calibration=calibration.tolist(),
                solutions=sorted(solutions, key=lambda v: v["score"]), calls=simulator.calls)


def choose_starts(calibration, anchors):
    widths = RANGES[:, 1] - RANGES[:, 0]
    nearest = sorted(anchors, key=lambda a: (np.linalg.norm((a["calibration"] - calibration) / widths),
                                              a["index"]))[:STARTS]
    # Best pulse at the closest anchor is shared with the one-start arm.
    pool = [np.array(s["pulse"]) for a in nearest for s in a["solutions"]
            if s["score"] <= max(1.0, 2 * a["solutions"][0]["score"])]
    chosen = [pool.pop(0)]
    while len(chosen) < STARTS:
        distances = [min(np.linalg.norm(x - y) for y in chosen) for x in pool]
        chosen.append(pool.pop(int(np.argmax(distances))))
    return chosen


def run_arm(calibration, angle_index, starts):
    angle = ANGLES[angle_index]
    simulator = Simulator(calibration, angle, SEARCH_SLICES, SEARCH_ORDER)
    if len(starts) == 1:
        records = search(simulator, starts[0], ONLINE_CALLS)
        winner = 0
    else:
        probes = [search(simulator, start, PROBE) for start in starts]
        winner = min(range(len(starts)), key=lambda i: best(probes[i])[1])
        records = search(simulator, starts[winner], ONLINE_CALLS - (len(starts) - 1) * PROBE,
                         probes[winner])
    x, score = best(records)
    if simulator.calls != ONLINE_CALLS:
        raise RuntimeError(f"Unequal budget: {simulator.calls}")
    audits = [Simulator(calibration, angle, n, AUDIT_ORDER).metrics(x).tolist() for n in AUDIT_SLICES]
    return dict(pulse=x.tolist(), search_score=score, winner=winner, calls=simulator.calls,
                audit=audits, passed=bool(np.all(np.array(audits[-1]) <=
                                                   [INFIDELITY_LIMIT, LEAKAGE_LIMIT])))
