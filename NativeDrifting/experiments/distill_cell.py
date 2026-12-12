"""Paid development comparison of shallow unitary circuits on one hidden teacher instance."""
import json
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

from distill_circuits import BudgetEnd, Device, circuit, product_inputs, score, teachers


def proposals(device, side, query, count, bandwidth, squared):
    handles = device.draw(side, count)
    repeats = np.ones(count, int) if squared else device.rng.poisson(bandwidth, count)
    tests = device.read(side, np.repeat(handles, repeats), query)
    failures = np.bincount(np.repeat(np.arange(count), repeats), weights=1-tests, minlength=count)
    device.proposals += count
    device.rejections += int(np.count_nonzero(failures))
    return handles[failures == 0]


def frozen_gradient(arm, device, side, query, shifts, s):
    batch = s["gradient_shots"]
    accepted = proposals(device, side, query, batch, s["bandwidth"], arm == "mmd2")
    if arm == "qdm":
        while len(accepted) < batch:
            extra = proposals(device, side, query, batch-len(accepted), s["bandwidth"], False)
            accepted = np.concatenate((accepted, extra))
    high, low = (device.read(side, accepted, reader) for reader in shifts)
    # MMD uses one proposal per trial (rejected trials contribute zero).
    # For F² the derivative factor is 2F, for exp it is lambda*k.
    factor = {"qdm": s["bandwidth"], "mmd-exp": s["bandwidth"], "mmd2": 2}[arm]
    return factor*(high-low).sum()/(2*batch)


def plan_matching(device, readers, mode, shots):
    k = len(readers)
    events = device.draw("P", k)
    handles = np.repeat(events, shots)
    matrix = np.stack([device.read("P", handles, v, mode).reshape(k, shots).mean(axis=1)
                       for v in readers])
    row, col = linear_sum_assignment(1-matrix)
    return events[col[np.argsort(row)]]


def coordinate_update(arm, device, angles, coordinate, s):
    n, batch = device.n, s["gradient_shots"]
    current = np.stack([circuit(a, n) for a in angles])
    device.freeze(current)
    matches = None
    mode = {"lhst": "local", "product-erm": "product", "ot-local": "local-ot"}.get(arm, "global")
    if arm.startswith("ot-"):
        matches = plan_matching(device, current, mode, s["plan_shots"])
    gradient = np.zeros(len(angles))
    perturb = np.zeros(angles.shape[1])
    perturb[coordinate] = np.pi/2
    for j, a in enumerate(angles):
        shifts = (circuit(a+perturb, n), circuit(a-perturb, n))
        if arm in ("qdm", "mmd-exp", "mmd2"):
            p = frozen_gradient(arm, device, "P", current[j], shifts, s)
            q = frozen_gradient(arm, device, "Q", current[j], shifts, s)
            gradient[j] = p-q
        else:
            handles = (np.repeat(matches[j], batch) if matches is not None else device.draw("P", batch))
            inputs = product_inputs(n, batch, device.rng) if mode == "product" else None
            high, low = (device.read("P", handles, v, mode, inputs) for v in shifts)
            gradient[j] = (high-low).mean()/2
    return gradient


def train(arm, target, start, probes, n, seed, rate, s):
    order_rng, rng = (np.random.default_rng(r) for r in np.random.SeedSequence(seed).spawn(2))
    limits = s["readout_budgets"]
    device = Device(target, n, limits[-1], rng)
    def bill():
        return device.bill(s["teacher_layers"], s["student_layers"])
    angles = start.copy()
    first, second = np.zeros_like(start), np.zeros_like(start)
    width = start.shape[1]
    updates = 0
    snapshots = []
    secondary = {}
    secondary_limits = {"teacher_forward": s["teacher_budget"],
                        "logical_cx": s["cx_budget_per_bond"]*(n-1)}
    def snapshot(paid):
        student = np.stack([circuit(a, n) for a in angles])
        return dict(updates=updates, paid=paid, **score(target, student, probes))
    def save(limit, paid):
        snapshots.append(dict(limit=limit, **snapshot(paid)))
    def record_crossings(before):
        after = bill()
        for resource, limit in secondary_limits.items():
            if resource not in secondary and after[resource] > limit:
                secondary[resource] = dict(limit=limit, **snapshot(before))
    while len(snapshots) < len(limits):
        if updates % width == 0:
            order = order_rng.permutation(width)
        j = order[updates % width]
        before = bill()
        try:
            g = coordinate_update(arm, device, angles, j, s)
        except BudgetEnd:
            record_crossings(before)
            while len(snapshots) < len(limits):
                save(limits[len(snapshots)], before)
            break
        spent = device.p + device.q
        record_crossings(before)
        while len(snapshots) < len(limits) and limits[len(snapshots)] < spent:
            save(limits[len(snapshots)], before)
        # Each angle has its own Adam clock, incremented once per complete sweep.
        t = updates//width+1
        first[:, j] = .9*first[:, j]+.1*g
        second[:, j] = .999*second[:, j]+.001*g*g
        angles[:, j] += rate*(first[:, j]/(1-.9**t))/(np.sqrt(second[:, j]/(1-.999**t))+1e-8)
        updates += 1
        if len(snapshots) < len(limits) and spent == limits[len(snapshots)]:
            save(spent, bill())
    executed = bill()
    if executed["teacher_forward"]+executed["student_forward"] != limits[-1] or executed["student_inverse"] != limits[-1]:
        raise ValueError("Incomplete or unbalanced execution bill")
    for p in snapshots:
        if p["paid"]["student_inverse"] > p["limit"]:
            raise ValueError("Unpaid snapshot")
    return dict(curve=snapshots, secondary=secondary, executed=executed, student_angles=angles.tolist())


def evaluate(s, cell):
    n, k, seed = cell["qubits"], cell["branches"], cell["seed"]
    streams = np.random.SeedSequence(seed).spawn(4)
    target, field = teachers(n, k, s["teacher_layers"], np.random.default_rng(streams[0]))
    start = np.random.default_rng(streams[1]).normal(0, .15, (k, s["student_layers"]*(3*n-1)))
    rng = np.random.default_rng(streams[2])
    probes = rng.normal(size=(s["score_probes"], 2**n))+1j*rng.normal(size=(s["score_probes"], 2**n))
    probes /= np.linalg.norm(probes, axis=1, keepdims=True)
    common_seed = int(streams[3].generate_state(1)[0])
    arms = s["unitary_arms"] if k == 1 else s["ensemble_arms"]
    rows = {a: {str(rate): train(a, target, start, probes, n, common_seed, rate, s)
                for rate in s["learning_rates"]} for a in arms}
    initial = np.stack([circuit(a, n) for a in start])
    coarse = np.stack([circuit(np.tile(f/s["student_layers"], s["student_layers"]), n) for f in field])
    return {"metrics": {"accounting_error": 0}, "methods": rows, "initial": score(target, initial, probes),
            "coarse_whitebox": score(target, coarse, probes),
            "teacher_cx": 2*(n-1)*s["teacher_layers"], "student_cx": 2*(n-1)*s["student_layers"],
            "parameters_per_branch": start.shape[1]}


if __name__ == "__main__":
    request = json.load(sys.stdin)
    print(json.dumps(evaluate(request["settings"], request["cell"]), allow_nan=False))
