"""Finite-copy updates for three implementations on the QuDDPM ensemble tasks."""
import json
from pathlib import Path
import sys

import numpy as np

from collision_sampling import Bill
from collision_training import METHODS, accounts, calibration, check_accounts

BENCH = Path(__file__).resolve().parents[1] / "research/notes/2026-12-08-quddpm"
sys.path.insert(0, str(BENCH))
from bench_data import SPECS, score, target


def projector(v):
    return v[..., :, None] * v[..., None, :].conj()


def inner(left, right):
    return np.sum(left.conj() * right, axis=-1)


def accepted(pool, query, rng, bandwidth, bill):
    pending = np.arange(len(query))
    result = np.empty_like(query)
    while len(pending):
        candidate = pool[rng.integers(len(pool), size=len(pending))]
        fidelity = np.clip(abs(inner(query[pending], candidate))**2, 0, 1)
        tests = rng.poisson(bandwidth, len(pending))
        keep = rng.binomial(tests, fidelity) == tests
        result[pending[keep]] = candidate[keep]
        bill.candidates += len(pending)
        bill.tests += int(tests.sum())
        bill.anchors += int(keep.sum())
        pending = pending[~keep]
    return result


def collision(rho, query, anchor, phase, angle):
    # Rotate each fresh anchor about the frozen query, then trace out the anchor.
    rotated = anchor + ((1j*phase-1)*inner(query, anchor))[:, None]*query
    sigma = projector(rotated)
    product = sigma @ rho
    c = np.cos(angle)[..., None, None]
    s = np.sin(angle)[..., None, None]
    return c*c*rho + s*s*sigma - 1j*s*c*(product-product.conj().swapaxes(-1, -2))


def measure_tangent(rho, x, v, rng):
    # Eigenvalues +1, -1, 0 of |v><x|+|x><v|. One basis readout per shot.
    plus, minus = (x+v)/np.sqrt(2), (x-v)/np.sqrt(2)
    def probability(ket):
        return inner(ket, (rho @ ket[..., None])[..., 0]).real
    p = probability(plus)
    total = p + probability(minus)
    if np.min(p) < -1e-9 or np.min(total-p) < -1e-9 or np.max(total) > 1+1e-9:
        raise ValueError("Invalid tangent measurement probabilities")
    u = rng.random(len(x))
    return (u < p).astype(int) - ((p <= u) & (u < total)).astype(int)


def gradient(method, bases, pool, repeats, s, gain, rng, bills):
    k, d, _ = bases.shape
    ticket, axis, imag, _ = np.indices((k, d-1, 2, repeats)).reshape(4, -1)
    model = bases[:, :, 0]
    x = model[ticket]
    v = bases[ticket, :, axis+1] * (1j**imag)[:, None]
    if method == "serial":
        rho = projector(x)
        for side, source, bill in ((1, pool, bills[0]), (-1, model, bills[1])):
            for phase in (-1, 1):
                anchor = accepted(source, x, rng, s["bandwidth"], bill)
                rho = collision(rho, x, anchor, phase, -phase*side*s["serial_angle"])
        multiplier = gain
    else:
        side = rng.choice([-1, 1], len(x))
        anchor = np.empty_like(x)
        for sign, source, bill in ((1, pool, bills[0]), (-1, model, bills[1])):
            mask = side == sign
            anchor[mask] = accepted(source, x[mask], rng, s["bandwidth"], bill)
        if method == "single":
            phase = rng.choice([-1, 1], len(x))
            rho = collision(projector(x), x, anchor, phase, -phase*side*s["single_angle"])
            multiplier = gain
        else:
            rho = projector(anchor)
            multiplier = 2*side
    bits = multiplier*measure_tangent(rho, x, v, rng)
    components = bits.reshape(k, d-1, 2, repeats).mean(axis=3)/2
    return components[:, :, 0] + 1j*components[:, :, 1]


def rotate(bases, displacement):
    # Exponential of |w><0|-|0><w| in each student's known local basis.
    k, d, _ = bases.shape
    length = np.linalg.norm(displacement, axis=1)
    sine = displacement * np.sinc(length/np.pi)[:, None]
    gate = np.tile(np.eye(d, dtype=complex), (k, 1, 1))
    gate[:, 0, 0] = np.cos(length)
    gate[:, 1:, 0] = sine
    gate[:, 0, 1:] = -sine.conj()
    gate[:, 1:, 1:] -= .5*projector(displacement)*np.sinc(length/(2*np.pi))[:, None, None]**2
    return bases @ gate


def initial_bases(rng, k, d):
    a = rng.normal(size=(k,d,d)) + 1j*rng.normal(size=(k,d,d))
    q, r = np.linalg.qr(a)
    phases = np.diagonal(r, axis1=1, axis2=2)
    return q*(phases/np.abs(phases))[:, None, :]


def train(method, start, pool, s, rng):
    bases = start.copy()
    bills = [Bill(), Bill()]
    steps = shots = 0
    k, d, _ = start.shape
    gain = calibration(s)[method]
    points = []
    budgets = s["budgets"]
    # Score the last fully paid update below each limit. Keep the crossing
    # batch bill separately, so partial budget and simulator work are visible.
    while len(points) < len(budgets):
        budget = budgets[len(points)]
        before = accounts(method, shots, *bills)
        used = before["P"]["copies"]
        remaining = budget-used
        # Improve the resolution near a spending boundary with a balanced batch.
        repeats = 1 if remaining < s["tail_copies"] else s["repeats"]
        direction = gradient(method, bases, pool, repeats, s, gain, rng, bills)
        shots += k*(d-1)*2*repeats
        actual = bills[0].tests + bills[0].anchors
        if actual > budget:
            points.append((budget, bases.copy(), before, steps))
        rate = s["learning_rate"]/(1+used/budgets[-1])
        # Unit shots in a short final batch have the same weight as in a full one.
        bases = rotate(bases, rate*(repeats/s["repeats"])*direction)
        steps += 1
        if steps > s["step_limit"]:
            raise ValueError("Target budget not reached before the registered step limit")
    return points, accounts(method, shots, *bills)


def evaluate(s, cell):
    task = cell["task"]
    d = SPECS[task][2]
    streams = [np.random.default_rng(x) for x in np.random.SeedSequence(cell["seed"]).spawn(7)]
    pool = target(task, streams[0], s["train_events"])
    start = initial_bases(streams[1], s["tickets"], d)
    ref = [target(task, streams[2], s["score_events"]) for _ in range(s["score_batches"])]
    labels = streams[3].integers(s["tickets"], size=(s["score_batches"], s["score_events"]))

    def held_out(bases):
        values = [score(task, bases[idx, :, 0], truth) for idx, truth in zip(labels, ref)]
        return dict(zip(("ot", "observable", "target_observable"), np.mean(values, axis=0).tolist()))

    initial = held_out(start)
    real = [score(task, target(task, streams[2], len(truth)), truth)[0] for truth in ref]
    curves, audit = {}, {}
    valid = True
    for method, rng in zip(METHODS, streams[4:]):
        points, end = train(method, start, pool, s, rng)
        audit[method] = end
        curves[method] = []
        for budget, bases, bill, steps in points:
            defect = np.max(abs(bases.conj().swapaxes(1,2) @ bases-np.eye(d)))
            valid &= bool(defect < 1e-8 and check_accounts(method, bill)
                          and 0 <= budget-bill["P"]["copies"] and steps > 0)
            curves[method].append(dict(budget=budget, step=steps, train=bill, **held_out(bases)))
        valid &= check_accounts(method, end)
    return {"metrics":{"accounting_error": int(not valid)}, "curves":curves, "audit":audit,
            "initial":initial, "real_to_real_ot":float(np.mean(real))}


if __name__ == "__main__":
    request = json.load(sys.stdin)
    print(json.dumps(evaluate(request["settings"], request["cell"]), allow_nan=False))
