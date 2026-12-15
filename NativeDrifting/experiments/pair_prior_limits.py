"""NATIVE-040. Integrate the decision payoffs; no Monte Carlo or fitting."""
import json
import sys

import numpy as np

X, Y, Z = np.eye(3)
SQ2 = np.sqrt(2)


def rotations(count, ncos):
    def rz(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    az = [rz(a * 2 * np.pi / count) for a in range(count)]
    for c, w in zip(*np.polynomial.legendre.leggauss(ncos)):
        s = np.sqrt(1 - c*c)
        ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        for left in az:
            for right in az:
                yield w/(2*count**2), left @ ry @ right


def evaluate(cfg):
    errors = []

    def check(value, expected):
        errors.append(float(np.max(np.abs(np.asarray(value) - expected))))

    def decision(t, axes, actions):
        # Bell in the given frame vs. product Z,X and use the parity sign.
        local = [((Z + s*X)/SQ2, (1 + s*t[2, 0])/2) for s in (1, -1)]
        joint = [(v, (1 - n@t@n)/2) for n, v in zip(axes, actions)]
        result = []
        for choices in [local, joint]:
            check(sum(p for _, p in choices), 1)
            for v, p in choices:
                if not -1e-12 <= p <= 1+1e-12:
                    raise ValueError("invalid probability")
                check(v@v, 1)
            result.append(sum(p*(v@t@v - t[2, 2]) for v, p in choices))
        return np.array(result)

    directional = []
    r = cfg["radius"]
    for p in cfg["axis_mass"]:
        a, b = r*r*p, r*r*(1-p)
        f = np.hypot(a, b)
        norm = np.hypot(f, a)
        n1 = (a*Z + f*X)/norm
        m = (f*Z - a*X)/norm
        axes = np.array([n1, (m + Y)/SQ2, (m - Y)/SQ2])
        check(axes @ axes.T, np.eye(3))
        actions = []
        for n in axes:
            slope = -n[2]*np.array([a*n[0], b*n[1], 0])
            check(np.linalg.norm(slope), f*n[2]**2)
            actions.append((Z + slope/np.linalg.norm(slope))/SQ2)
        gains = np.zeros(2)
        for prob, v in [(p, X), (1-p, Y)]:
            for sign in (1, -1):
                t = np.eye(3)/3 + sign*r*(np.outer(v, Z) + np.outer(Z, v))
                gains += prob/2*decision(t, axes, actions)
        check(gains, [a, f])
        directional.append(dict(p=p, separable=gains[0], joint=gains[1], ratio=gains[1]/gains[0]))

    uniform = []
    nodes = list(rotations(cfg["azimuths"], cfg["cosines"]))
    check(sum(w for w, _ in nodes), 1.0)
    if len(nodes) > 1000:
        raise ValueError("node budget exceeded")
    for spectrum in cfg["spectra"]:
        gains = np.zeros(2)
        mean = np.zeros((3, 3))
        for weight, rotation in nodes:
            t = rotation @ np.diag(spectrum) @ rotation.T
            # Return an axis perpendicular to the observed triplet axis.
            gains += weight*decision(t, (X, Y, Z), (Y, Z, X))
            mean += weight*t
        check(mean, np.eye(3)/3)
        bound = float(np.linalg.norm(np.array(spectrum)-1/3)**2/10)
        check(gains, [bound, bound])
        uniform.append(dict(spectrum=spectrum, separable=gains[0], joint=gains[1], bound=bound))
    if not np.isfinite(errors).all():
        raise ValueError("nonfinite discrepancy")
    return dict(metrics=dict(max_identity_error=max(errors)), checks=len(errors),
                rotation_count=len(nodes), directional=directional, uniform=uniform)


if __name__ == "__main__":
    job = json.load(sys.stdin)
    if job["cell"]["id"] != "priors":
        raise ValueError("unexpected cell")
    print(json.dumps(evaluate(job["settings"]), allow_nan=False))
