"""NATIVE-044: fixed input packets. Rotation-averaged one-step decisions."""
import json
import sys
from itertools import product

import numpy as np

from collision_output import SINGLET, TRIPLET, X, Z, pair, projector, rho
from collision_writeback import I16, strategies, swap

GAMMA = np.pi/6


def basis_and_measurements(check):
    ops = strategies(check)
    bells = [projector(v) for v in [*TRIPLET.T, SINGLET]]
    within = np.array([np.kron(a, b) for a, b in product(bells, repeat=2)])
    cross = swap(1, 2) @ within @ swap(1, 2)
    support = (I16+swap(0, 1))/2
    triplets = support @ ((I16+swap(2, 3))/2)
    j2 = sum(swap(i, j) for i in range(4) for j in range(i+1, 4))
    sectors = []
    for value in (0, 2, 6):
        p = triplets
        for other in (0, 2, 6):
            if value != other:
                p = p @ ((j2-other*I16)/(value-other))
        sectors.append(p)
    sectors.append(support-triplets)
    p0, p1, p2, extra = sectors
    check(np.trace(sectors, axis1=1, axis2=2), [1, 3, 5, 3])
    check(sum(sectors), support)
    w = 5*p0/3 - 5*p1/6 + p2/6
    base = support/12
    measurements = {"blind": [I16], "within": within, "cross": cross, "spin": sectors}
    for name in ("two", "three", "joint"):
        measurements["parity" if name == "joint" else name] = [
            (I16+ops[name])/2, (I16-ops[name])/2]
    # Cross-check probabilities of each sector before rotation averaging.
    for phi in np.arange(12)*np.pi/12:
        teacher = sum(pair(np.cos(a)*Z+np.sin(a)*X) for a in (phi-GAMMA, phi+GAMMA))/2
        packet = np.kron(teacher, np.kron(rho(Z), rho(X)))
        for p in sectors:
            check(np.trace(p @ packet), np.trace(p @ (base+np.sin(2*phi)*w/80)))
        for name in ("two", "three", "parity"):
            for eff in measurements[name]:
                check(np.trace(eff @ packet), np.trace(eff @ (base+np.sin(2*phi)*w/80)))
    check(extra @ w, 0.)
    return measurements, base, w


def fit(p, signal):
    """p and signal are Pr(y) and E[4 T_be 1_y], never the hidden phase."""
    a = -p*np.cos(2*GAMMA)
    b = signal-p*np.sin(2*GAMMA)
    return np.arctan2(b, a)/2, float(np.sum(np.hypot(a, b)-a)/8)


def score(phi, conditional, alpha, threshold, check):
    axes = phi[:, None] + np.array([-GAMMA, GAMMA])
    z = np.stack((np.cos(axes), np.sin(axes)), axis=2)
    target = z.transpose(0, 2, 1) @ z / 2
    student = np.stack([alpha, np.full_like(alpha, GAMMA)], axis=1)
    v = np.stack((np.cos(student), np.sin(student)), axis=2)
    q = v.transpose(0, 2, 1) @ v / 2
    costs = ((target[:, None]-q)**2).sum(axis=(2, 3))/2
    f = (1 + np.abs(np.cos(axes[:, None, :, None]-student[None, :, None, :])))/2
    straight = f[:, :, (0, 1), (0, 1)]
    crossed = f[:, :, (0, 1), (1, 0)]
    fidelity = np.maximum(straight.mean(axis=2), crossed.mean(axis=2))
    both = np.maximum(straight.min(axis=2), crossed.min(axis=2)) >= threshold
    check(conditional.sum(axis=1), 1.)
    check(min(0., conditional.min()), 0.)

    def mean(arr):
        return float(np.sum(arr * conditional)/len(phi))

    return {"loss": mean(costs), "match_error": mean(1-fidelity), "coverage": mean(both)}


def evaluate(settings):
    errors = []

    def check(x, y):
        errors.append(float(np.max(np.abs(np.asarray(x)-y))))

    measurements, base, w = basis_and_measurements(check)
    phi = (np.arange(settings["nodes"])+.5)*np.pi/settings["nodes"]
    sine = np.sin(2*phi)
    initial = score(phi, np.ones((len(phi), 1)), np.zeros(1), settings["coverage"], check)
    rows = {}
    extra = {}
    for name, effects in measurements.items():
        p = np.einsum("yij,ji->y", effects, base).real
        slope = np.einsum("yij,ji->y", effects, w).real / 80
        check(p.sum(), 1.)
        check(slope.sum(), 0.)
        check(min(0., (p-abs(slope)).min()), 0.)
        keep = p > 1e-12
        p, slope = p[keep], slope[keep]
        conditional = p + sine[:, None]*slope
        alpha, gain = fit(p, slope/2)
        check(conditional.mean(axis=0), p)
        check(sine @ conditional / len(phi), slope/2)
        stats = score(phi, conditional, alpha, settings["coverage"], check)
        check(initial["loss"]-stats["loss"], gain)
        # For independent Haar teacher, E[(b.T @ T @ e)^2] = 7/240.
        stress_alpha, stress_gain = fit(p, slope*(16*7/240))
        check(np.sum((-np.cos(2*GAMMA)*p*(np.cos(2*stress_alpha)-1)
                      +(slope*7/15-p*np.sin(2*GAMMA))*np.sin(2*stress_alpha))/8), stress_gain)
        rows[name] = dict(gain=gain, extra_gain=gain-3/16, stress_gain=stress_gain,
                          alpha=alpha.tolist(), p=p.tolist(), slope=slope.tolist(), **stats)
        if name in ("two", "three", "parity"):
            # Separate signed readouts: invariant effects make outcomes
            # independent given the relative angle. Q_be = sin(2 gamma)/4.
            q = p+np.sin(2*GAMMA)*slope
            cond = (conditional[:, :, None]*q).reshape(len(phi), 4)
            signs = np.array([0., 2., -2., 0.])
            yz = cond.mean(axis=0)
            yx = sine @ cond / len(phi)
            a = np.cos(2*GAMMA)*(yz[1]+yz[2])
            b = yx[1]-yx[2]-np.sin(2*GAMMA)*(yz[1]-yz[2])
            eta = np.arctan2(b, -a)/4
            alt = score(phi, cond, eta*signs, settings["coverage"], check)
            check(initial["loss"]-alt["loss"], (np.hypot(a, b)+a)/8)
            extra[name] = dict(eta=eta, gain=initial["loss"]-alt["loss"], **alt)
    check(rows["blind"]["gain"], 3/16)
    if not np.all(np.isfinite(errors)):
        raise ArithmeticError("invalid residual")
    return dict(checks=len(errors), before=initial, known_q=rows, signed_extra_q=extra,
                metrics=dict(max_error=max(errors),
                             over_full_bell=rows["spin"]["gain"]-rows["cross"]["gain"],
                             bell_over_three=rows["cross"]["gain"]-rows["three"]["gain"]))


if __name__ == "__main__":
    job = json.load(sys.stdin)
    if job["cell"]["id"] != "axes":
        raise ValueError("unknown cell")
    print(json.dumps(evaluate(job["settings"]), allow_nan=False))
