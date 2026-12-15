"""NATIVE-046: recheck NATIVE-045 with posterior calibration separated from
angular bias. The old signed entry remains untouched, including its failed test.
"""
from trine_exchange import (BRANCH, DELTA, DIMS, I64, PERMS, SIGNS,
                            SINGLET, TRIPLET, bell_table, bound, distributions,
                            network, phases, sectors, swap, tensor, trine)
import json
import sys
import numpy as np


def deployment(probs, check):
    weights = probs.mean(axis=0)
    keep = weights > 1e-14
    check(weights.sum(), 1.)
    check(min(0., probs.min()), 0.)
    check(probs[:, ~keep].sum(), 0.)
    m = SIGNS @ probs[:, keep]/(2*weights[keep])
    check(weights[keep] @ m, 0.)
    check(max(0., np.max(abs(m))-1), 0.)
    alpha = np.arctan2(m*np.sin(DELTA), np.cos(DELTA))
    check(weights[keep] @ np.tan(alpha), 0.)
    initial = np.sin(DELTA/2)**2
    score = 0.
    moments = []
    for sign, row in zip(SIGNS, probs[:, keep]):
        angles = alpha[:, None, None]+BRANCH[None, None, :] - (sign*DELTA+BRANCH[PERMS])[None, :, :]
        loss = (np.sin(angles/2)**2).mean(axis=2).min(axis=1)
        check(loss, np.sin((alpha-sign*DELTA)/2)**2)
        score += float(row @ loss)/2
        moments.append(float(row @ alpha))
    gain = weights[keep] @ (np.hypot(np.cos(DELTA), m*np.sin(DELTA))-np.cos(DELTA))/2
    check(gain, initial-score)
    # For a trine every branch has the same kernel mean. Check the
    # F^3-optimal decision (+/- delta) using actual ensemble moment distances.
    gains3 = []
    for sign in SIGNS:
        target = trine(sign*DELTA, 3)
        gains3.append([np.linalg.norm(target-trine(a, 3))**2 for a in (0., DELTA, -DELTA)])
    costs3 = np.array(gains3)
    gain3 = np.mean(costs3[:, 0])-np.sum(np.min(probs.T @ costs3[:, 1:], axis=1))/2
    check(gain3, weights[keep] @ abs(m)/16)
    return dict(gain=float(gain), loss=score, mean_alpha=moments,
                angle_min=float(min(alpha)), angle_max=float(max(alpha)),
                sign_accuracy=float(np.max(probs, axis=0).sum()/2),
                mmd3_opt_gain=float(gain3))


def disturbance(states, pulses, rate, scale=1.):
    """Local complete replacement with probability rate after each pulse."""
    out = states.astype(complex)
    for i, j, angle in pulses:
        gate = np.cos(angle*scale)*I64 - 1j*np.sin(angle*scale)*swap(i, j)
        out = gate @ out @ gate.conj().T
        if rate:
            axes = [i, j]+[k for k in range(6) if k not in (i, j)]
            index = np.arange(64).reshape([2]*6).transpose(axes).ravel()
            sub = out[:, index, :][:, :, index].reshape(-1, 4, 16, 4, 16)
            reduced = sub.trace(axis1=1, axis2=3)
            replaced = np.kron(np.eye(4)/4, reduced)
            inverse = np.argsort(index)
            out = (1-rate)*out + rate*replaced[:, inverse, :][:, :, inverse]
    return out


def physical_checks(plus, ps, pulses, k, full, settings, check):
    # Explicit Born probabilities after every pulse, bypassing the sector transition table.
    bell = np.column_stack((TRIPLET, SINGLET))
    basis = tensor(bell, bell, bell).reshape(*([2]*6), 64)
    basis = basis.transpose(0, 2, 4, 1, 3, 5, 6).reshape(64, 64)
    count = np.eye(4)[k]
    states = np.einsum("sj,jab->sab", plus / DIMS, ps)

    def test_noise(rate, scale):
        out = disturbance(states, pulses, rate, scale)
        check(out, out.conj().transpose(0, 2, 1))
        check(min(0., np.linalg.eigvalsh(out).min()), 0.)
        law = np.diagonal(basis.conj().T @ out @ basis, axis1=1, axis2=2)
        check(law.imag, 0.)
        if not rate and scale == 1.:
            check(law, full)
        return dict(rate=rate, scale=scale, full_gain=deployment(law.real, check)["gain"],
                    count_gain=deployment(law.real @ count, check)["gain"])

    local = [test_noise(rate, 1.) for rate in settings["local_noise"]]
    scale = [test_noise(0., 1.+err) for err in settings["scale_error"]]
    return local, scale


def random_probe(pos, neg, check):
    check(pos[::-1], neg)
    both = np.concatenate([pos, neg], axis=1)/2
    stats = deployment(both, check)
    check(sum(stats["mean_alpha"]), 0.)
    check(stats["gain"], deployment(pos, check)["gain"])
    if stats["mean_alpha"][0] <= 0.:
        raise ArithmeticError("wrong averaged update")
    return stats


def mean_field(table, ps, fixed, check):
    """Re-use the exact decision fitted at +/- pi/6 for unseen relative phases."""
    p = fixed @ table
    actions = np.arctan2(np.sin(DELTA)*(SIGNS @ p), np.cos(DELTA)*p.sum(axis=0))
    slope = (SIGNS @ p) @ actions / 2
    for phi in np.linspace(-np.pi/3, np.pi/3, 17):
        shift = []
        for sign in SIGNS:
            raw = tensor(trine(phi, 3), trine(sign*DELTA, 3))
            sectors_p = np.einsum("jab,ba->j", ps, raw)
            shift.append(sign*sectors_p @ table @ actions)
        check(np.mean(shift), slope*np.sin(3*phi))
    return float(slope)


def evaluate(settings):
    errors = []

    def check(x, y):
        errors.append(float(np.max(np.abs(np.asarray(x)-y))))

    ps, sym_a = sectors(check)
    for r in (1, 2):
        check(trine(DELTA, r), trine(-DELTA, r))
        for a in np.linspace(0, 2*np.pi/3, 9):
            check(trine(a, r), trine(0, r))
            check(np.linalg.norm(trine(a, 3)-trine(DELTA, 3))**2,
                  (1-np.cos(3*(a-DELTA)))/16)
    probs = distributions(DELTA, ps, check)
    opposite = distributions(-DELTA, ps, check)
    ideal = deployment(probs, check)
    check(ideal["sign_accuracy"], 33/64)
    parts = bound(probs, ps, check)
    gap = sum(x["gap"] for x in parts)
    ceiling = ideal["gain"]-gap
    for factor in settings["probe_offsets_pi"]:
        z = np.sin(3*factor*np.pi)
        probe = distributions(factor*np.pi, ps, check)
        check(probe, probs.mean(axis=0)+z*(probs-probs.mean(axis=0)))
        check(max(0., deployment(probe, check)["gain"]-z*z*gap-ceiling), 0.)

    rows = {}
    for name, rounds in phases().items():
        u, pulses = network(rounds, sym_a, check)
        table, k = bell_table(u, ps, check)
        count = np.eye(4)[k]
        transition = table @ count
        check(transition @ (-1.)**np.arange(4), (-1.)**np.arange(3, -1, -1))
        if name == "direct":
            check(transition @ np.arange(4), 2-np.arange(4)*(1+np.arange(4))/6)
        if name == "seven":
            check(transition[0, 1], 1/32)
            check(transition[1, 0], 1/96)
        if name == "fourteen":
            mislabel = float(max(1-np.diag(transition[:, ::-1])))
            check(transition, np.eye(4)[:, ::-1])
        full = probs @ table
        parity = deployment(full @ np.eye(2)[k % 2], check)
        check(parity["sign_accuracy"], ideal["sign_accuracy"])
        check(parity["mmd3_opt_gain"], ideal["mmd3_opt_gain"])
        stats = deployment(full, check)
        if name == "direct":
            bias_error = abs(sum(parity["mean_alpha"])-3.0038917034e-6)
        neg = opposite @ table
        fair_full = random_probe(full, neg, check)
        fair_count = random_probe(full @ count, neg @ count, check)
        slope = mean_field(table @ count, ps, probs, check)
        check(slope, fair_count["mean_alpha"][0])
        local, scale = physical_checks(probs, ps, pulses, k, full, settings, check)
        if name == "direct":
            check(max(stats["gain"]-ceiling, 0.), 0.)
        if name == "fourteen":
            check(stats["gain"], ideal["gain"])
        noise = []
        for rate in settings["white_noise"]:
            v = (1-rate)**len(pulses)
            noisy = v*full + (1-v)/64
            noise.append({"rate": rate, "full_gain": deployment(noisy, check)["gain"],
                          "count_gain": deployment(noisy @ count, check)["gain"]})
        rows[name] = dict(pulses=pulses, count_given_j=transition.tolist(), full=stats,
                          count=deployment(full @ count, check), parity=parity, noise=noise,
                          fair_full=fair_full, fair_count=fair_count, drift_slope=slope,
                          local_noise=local, scale_error=scale)
    if not np.isfinite(errors).all():
        raise ValueError("nonfinite residual")
    return dict(checks=len(errors), sectors=probs.tolist(), ideal=ideal, certificates=parts,
                ceiling=ceiling, rows=rows, seven_margin=rows["seven"]["count"]["gain"]-ceiling,
                metrics=dict(max_error=max(errors), bias_replay_error=bias_error, mislabel=max(0., mislabel),
                             over_adaptive_ceiling=rows["fourteen"]["count"]["gain"]-ceiling))


if __name__ == "__main__":
    job = json.load(sys.stdin)
    if job["cell"]["id"] != "trine":
        raise ValueError("unknown cell")
    print(json.dumps(evaluate(job["settings"]), allow_nan=False))
