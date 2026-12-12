"""Single-circuit step decay and matched training for the circuit-distillation variance pilot."""
import numpy as np

from distill_cell import coordinate_update, train
from distill_circuits import BudgetEnd, Device, circuit, score, teachers


def paired_inputs(n, k, teacher, restart, s):
    streams = np.random.SeedSequence(teacher).spawn(4)
    target, _ = teachers(n, k, s["teacher_layers"], np.random.default_rng(streams[0]))
    rng = np.random.default_rng(streams[2])
    shape = (s["score_probes"], 2**n)
    probes = rng.normal(size=shape) + 1j*rng.normal(size=shape)
    probes /= np.linalg.norm(probes, axis=1, keepdims=True)
    init, training = (streams[1], streams[3]) if restart == 0 else np.random.SeedSequence(
        [10, teacher, restart]).spawn(2)
    start = np.random.default_rng(init).normal(0, .15, (k, s["student_layers"]*(3*n-1)))
    return target, start, probes, int(training.generate_state(1)[0])


def step_rate(rate, used, base_reads):
    if used >= 3*base_reads//4:
        return rate/10
    if used >= base_reads//2:
        return rate/3
    return rate


def scheduled_single(arm, target, start, probes, n, seed, rate, s):
    """Coordinate Adam with explicit budget-based decay; paid batches and RNG match fixed Adam."""
    limits = s["readout_budgets"]
    order_rng, rng = (np.random.default_rng(r) for r in np.random.SeedSequence(seed).spawn(2))
    device = Device(target, n, limits[-1], rng)
    angles = start.copy()
    width = angles.shape[1]
    first, second = np.zeros_like(angles), np.zeros_like(angles)
    curve, secondary = [], {}
    updates = 0
    axes = {"teacher_forward":s["teacher_budget"], "logical_cx":s["cx_budget_per_bond"]*(n-1)}

    def bill():
        return device.bill(s["teacher_layers"], s["student_layers"])

    def point(limit, paid):
        return dict(limit=limit, updates=updates, paid=paid,
                    **score(target, np.stack([circuit(a, n) for a in angles]), probes))

    while len(curve) < len(limits):
        if updates % width == 0:
            order = order_rng.permutation(width)
        j = order[updates % width]
        before = bill()
        ended = False
        try:
            gradient = coordinate_update(arm, device, angles, j, s)
        except BudgetEnd:
            ended = True
        after = bill()
        for key, cap in axes.items():
            if key not in secondary and after[key] > cap:
                secondary[key] = point(cap, before)
        while len(curve) < len(limits) and (ended or limits[len(curve)] < after["student_inverse"]):
            curve.append(point(limits[len(curve)], before))
        if ended:
            break
        t = updates//width + 1
        first[:,j] = .9*first[:,j] + .1*gradient
        second[:,j] = .999*second[:,j] + .001*gradient*gradient
        eta = step_rate(rate, before["student_inverse"], s["base_reads"])
        angles[:,j] += eta*(first[:,j]/(1-.9**t))/(np.sqrt(second[:,j]/(1-.999**t))+1e-8)
        updates += 1
        if len(curve) < len(limits) and limits[len(curve)] == after["student_inverse"]:
            curve.append(point(after["student_inverse"], after))
    return dict(curve=curve, secondary=secondary, executed=bill(), student_angles=angles.tolist())


def fit_methods(n, k, teacher, restart, s, schedules):
    target, start, probes, seed = paired_inputs(n, k, teacher, restart, s)
    methods = {}
    for arm, schedule in schedules.items():
        if schedule["decay"] and k != 1:
            raise ValueError("Only single-circuit schedules may decay")
        fit_fn = scheduled_single if schedule["decay"] else train
        fit = fit_fn(arm, target, start, probes, n, seed, schedule["rate"], s)
        student = np.stack([circuit(a,n) for a in fit["student_angles"]])
        for key, value in score(target,student,probes).items():
            np.testing.assert_allclose(fit["curve"][-1][key], value, rtol=0, atol=1e-12)
        for p in [*fit["curve"], *fit["secondary"].values()]:
            b = p["paid"]
            if b["student_inverse"] != b["student_forward"]+b["teacher_forward"]:
                raise ValueError("Unbalanced readout bill")
        if (fit["executed"]["student_inverse"] != s["readout_budgets"][-1] or
                any(p["paid"]["student_inverse"] > p["limit"] for p in fit["curve"])):
            raise ValueError("Readout cap mismatch")
        methods[arm] = fit
    return methods
