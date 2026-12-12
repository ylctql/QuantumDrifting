"""Finite-copy direct readout with an optional replicator update on latent mass."""
from dataclasses import dataclass

import numpy as np

from benchmark_collisions import initial_bases, inner, measure_tangent, projector, rotate
from bench_data import target
from collision_sampling import Bill
from suite_sources import matching


ARMS = ("move", "mass", "joint")


@dataclass
class ScreenBill(Bill):
    passes: int = 0
    first_trials: int = 0
    first_passes: int = 0

    def counts(self):
        counts = super().counts()
        counts["rejected"] = self.candidates - self.passes
        return counts


def screened(pool, probs, x, rng, bandwidth, keep_anchor, bill):
    """One independent first proposal per slot. Only transport retries failures."""
    pending = np.arange(len(x))
    first = None
    anchor = np.empty_like(x) if keep_anchor else None
    while len(pending):
        if probs is None:
            indices = rng.integers(len(pool), size=len(pending))
        else:
            indices = rng.choice(len(pool), size=len(pending), p=probs)
        candidate = pool[indices]
        fidelity = np.clip(abs(inner(x[pending], candidate))**2, 0, 1)
        tests = rng.poisson(bandwidth, len(pending))
        accepted = rng.binomial(tests, fidelity) == tests
        bill.candidates += len(pending)
        bill.tests += int(tests.sum())
        bill.passes += int(accepted.sum())
        if first is None:
            first = accepted
            bill.first_trials += len(accepted)
            bill.first_passes += int(accepted.sum())
        if not keep_anchor:
            break
        anchor[pending[accepted]] = candidate[accepted]
        bill.anchors += int(accepted.sum())
        pending = pending[~accepted]
    return first, anchor


def update_mass(q, witness, rate):
    logits = np.log(q) + rate * (witness - q @ witness)
    exp = np.exp(logits - logits.max())
    return exp / exp.sum()


def observe(arm, bases, q, pool, rng, s, layout, bills):
    k, d, _ = bases.shape
    ticket, axis, imag = layout
    states = bases[:, :, 0]
    x = states[ticket]
    move = arm != "mass"
    if move:
        v = bases[ticket, :, axis + 1] * (1j**imag)[:, None]
    estimates, signals = [], []
    for source, probs, bill in zip((pool, states), (None, q), bills):
        first, anchor = screened(source, probs, x, rng, s["bandwidth"], move, bill)
        estimates.append(first.reshape(k, -1).mean(axis=1))
        if move:
            bits = measure_tangent(projector(anchor), x, v, rng)
            signals.append(bits.reshape(k, d-1, 2, -1).mean(axis=-1))
    tangent = None
    if move:
        components = (signals[0] - signals[1]) / 2
        tangent = components[:, :, 0] + 1j * components[:, :, 1]
    return estimates[0] - estimates[1], tangent


def read_bill(bills):
    sides = [b.counts() for b in bills]
    return {"P": sides[0], "Q": sides[1], "copies": sum(b["copies"] for b in sides),
            "tangent_readouts": sum(b["anchors"] for b in sides)}


def train(arm, start, pool, rng, s, budgets, score):
    bases = start.copy()
    k, d, _ = bases.shape
    q = np.full(k, 1/k)
    layout = np.indices((k, d-1, 2, s["repeats_per_side"])).reshape(4, -1)[:3]
    bills = [ScreenBill(), ScreenBill()]
    points = []
    step = 0
    while len(points) < len(budgets):
        before = read_bill(bills)
        witness, tangent = observe(arm, bases, q, pool, rng, s, layout, bills)
        spent = sum(b.tests + b.anchors for b in bills)
        while len(points) < len(budgets) and spent > budgets[len(points)]:
            points.append(dict(budget=budgets[len(points)], step=step, bill=before,
                               scores=score(bases, q)))
        if len(points) == len(budgets):
            break
        if arm != "move":
            q = update_mass(q, witness, s["mass_rate"] / (1 + step/12)**0.65)
        if arm != "mass":
            bases = rotate(bases, tangent * s["move_rate"] / (1 + before["copies"]/budgets[-1]))
        step += 1
    if not (min(q) > 0 and np.isclose(sum(q), 1) and
            np.max(abs(bases.conj().swapaxes(1, 2) @ bases - np.eye(d))) < 1e-8):
        raise ValueError("Invalid probability or unitary in trained generator")
    return {"curve": points, "executed": read_bill(bills)}


def real_rot(angle):
    return np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])


def discrete_score(truth, p, bases, q):
    cost = np.clip(1 - abs(bases[:, :, 0].conj() @ truth.T)**2, 0, 1)
    # Two target columns: allocate the first column to cheapest marginal costs.
    order = np.argsort(cost[:, 0] - cost[:, 1])
    mass = q[order]
    to_first = np.clip(p - (np.cumsum(mass) - mass), 0, mass)
    ot = to_first @ cost[order, 0] + (mass - to_first) @ cost[order, 1]
    # Equidistant output rays split their mass between the two target cells.
    tie = np.isclose(cost[:, 0], cost[:, 1], rtol=0, atol=1e-12)
    assigned = q @ np.where(tie, .5, cost[:, 0] < cost[:, 1])
    return {"ot": float(ot), "mass_error": float(abs(assigned-p)),
            "support_error": float(cost.min(axis=0).max())}


def build_task(task, s, source_rng, init_rng, score_rng):
    spec = s["tasks"][task]
    if task == "noise":
        pool = target("noise", source_rng, s["train_events"])
        start = initial_bases(init_rng, spec["tickets"], 4)
        refs = [target("noise", score_rng, s["score_events"]) for _ in range(s["score_batches"])]
        uniforms = score_rng.random((len(refs), s["score_events"]))
        angle = np.pi/3
        response = .55 * (.5 - np.sin(2*angle)/(4*angle))
        def score(bases, q):
            states = bases[:, :, 0]
            cdf = np.cumsum(q)
            cdf[-1] = 1
            samples = states[np.searchsorted(cdf, uniforms, side="right")]
            inferred = (q @ abs(states[:, 2])**2) / response
            return {"ot": float(np.mean([matching(x, y) for x, y in zip(samples, refs)])),
                    "p_xx_error": float(abs(inferred - .8)), "p_xx_unclipped": float(inferred)}
        return start, pool, score

    frame = initial_bases(source_rng, 1, 2)[0]
    separation = np.pi/3 if task == "tilted" else np.pi/2
    offset = .28 if task == "tilted" else 0
    p = .5 if task == "balanced" else source_rng.choice([.2, .8])
    truth = np.array([(frame @ real_rot(a))[:, 0] for a in (0, separation)])
    start = np.array([frame @ real_rot(a + offset) for a in (0, separation)])
    pool = truth[(source_rng.random(s["train_events"]) >= p).astype(int)]
    return start, pool, lambda bases, q: discrete_score(truth, p, bases, q)


def evaluate(s, stage, task, index):
    seed = np.random.SeedSequence([6102026, {"pilot": 1, "confirm": 2}[stage],
                                   list(s["tasks"]).index(task), index])
    source, init, score_seed, measurement = seed.spawn(4)
    start, pool, score = build_task(task, s, *(np.random.default_rng(seed) for seed in
                                             (source, init, score_seed)))
    uniform = np.full(len(start), 1/len(start))
    # Identical starting stream per arm; independent streams between repetitions.
    arms = {a: train(a, start, pool, np.random.default_rng(measurement), s,
                     s["tasks"][task]["budgets"], score) for a in ARMS}
    result = {"initial": score(start, uniform), "arms": arms}
    if task in ("aligned", "balanced"):
        # Known orthogonal query basis. Measuring each event once is deterministic
        # in this control. No event preparation label is revealed.
        born = abs(pool @ start[0, :, 0].conj())**2
        bits = np.random.default_rng(measurement).random(len(pool)) < born
        q0 = float(bits.mean())
        result["basis_count"] = {"P_copies": len(pool), "Q_copies": 0,
                                 "basis_readouts": len(pool), "q0": q0,
                                 "scores": score(start, np.array([q0, 1-q0]))}
    return result
