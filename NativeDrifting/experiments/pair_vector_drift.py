"""NATIVE-039. Exact Born probabilities, a single decision, no training data."""
import json
import sys
from itertools import product

import numpy as np

X, Y, B = np.eye(3)
PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
II = np.eye(4)
SIGMA = sum(np.kron(a, a) for a in PAULI)
SINGLET = (II - SIGMA) / 4
SQ2 = np.sqrt(2.0)


def spin(v):
    return np.einsum("k,kij->ij", v, PAULI)


def state(v):
    return (np.eye(2) + spin(v)) / 2


def pair_moment(t):
    return (II + sum(t[i, j] * np.kron(a, b) for i, a in enumerate(PAULI)
                     for j, b in enumerate(PAULI))) / 4


def bell(n):
    return (II + SIGMA - 2 * np.kron(spin(n), spin(n))) / 4


def frame(sign):
    for angle in np.arange(3) * (2*np.pi/3):
        t = sign * (X*np.cos(angle) + Y*np.sin(angle))
        yield bell((B + SQ2*t)/np.sqrt(3)), -t


def local(v):
    for i, j in product((-1, 1), repeat=2):
        yield np.kron(state(i*B), state(j*v)), i*j*v


def loss(t, b):
    return float(np.linalg.norm(t - np.outer(b, b))**2 / 2)


def evaluate(settings):
    errors = []

    def check(left, right):
        errors.append(float(np.max(np.abs(np.asarray(left)-right))))

    def outcomes(m, measurement):
        probs = []
        for effect, direction in measurement:
            p = np.trace(effect @ m)
            check(p.imag, 0)
            if not -1e-12 <= p.real <= 1+1e-12:
                raise ValueError("invalid probability")
            probs.append((p.real, direction))
        check(sum(p for p, _ in probs), 1)
        return probs

    def gain(t, actions):
        result = 0.0
        for prob, v in actions:
            student = (B + v)/SQ2
            check(student @ student, 1.0)
            result += prob * (loss(t, B) - loss(t, student))
        return result

    joint = list(frame(1))
    opposite = list(frame(-1))
    lx, ly = list(local(X)), list(local(Y))
    for measurement in [joint, opposite, lx, ly]:
        for effect, _ in measurement:
            check(effect, effect.conj().T)
            check(effect @ effect, effect)
            check(np.trace(effect), 1)
        check(sum(e for e, _ in measurement), II-SINGLET if len(measurement) == 3 else II)

    # Cartesian triplet basis up to one common phase.
    singlet = np.array([0, 1, -1, 0])/SQ2
    basis = np.column_stack([np.kron(s, np.eye(2)) @ singlet for s in PAULI])
    check(basis.conj().T @ basis, np.eye(3))
    operators = [(np.kron(spin(v), spin(B)) + np.kron(spin(B), spin(v)))/2 for v in (X, Y)]
    ax, ay = operators
    incompatibility = float(np.linalg.norm(ax@ay - ay@ax))
    check(incompatibility, SQ2)
    for meas, expected in [(joint, SQ2), (lx, 1), (ly, 1)]:
        slopes = [[np.trace(e @ a).real / 2 for a in operators] for e, _ in meas]
        check(sum(np.linalg.norm(k) for k in slopes), expected)

    rows = []
    for r in settings["radii"]:
        per_dir = []
        for t in (X, -X, Y, -Y):
            target = np.eye(3)/3 + r*(np.outer(B, t) + np.outer(t, B))
            axes = [(1/3+r, (B+t)/SQ2), (1/3-r, (B-t)/SQ2), (1/3, np.cross(B, t))]
            events = [(w/2, state(s*a)) for w, a in axes for s in (-1, 1)]
            check(sum(w*rho for w, rho in events), np.eye(2)/2)
            m = sum(w*np.kron(rho, rho) for w, rho in events)
            check(m, pair_moment(target))
            check(basis.conj().T @ m @ basis, (np.eye(3)-target)/2)
            check(np.trace(m@SINGLET), 0)
            j1 = outcomes(m, joint)
            x1, y1 = outcomes(m, lx), outcomes(m, ly)
            s1 = [(p/2, v) for p, v in x1 + y1]
            s2 = [(p*q, (v+u)/SQ2) for p, v in x1 for q, u in y1]
            check(sum(p*SQ2*v for p, v in j1), r*t)
            values = [gain(target, strat) for strat in (s1, j1, s2)]
            check(values, np.array([.5, 1/SQ2, 1/SQ2])*r*r)
            per_dir.append(values)
        means = np.mean(per_dir, axis=0)
        rows.append(dict(radius=r, separable_pair=float(means[0]), joint_pair=float(means[1]),
                         separable_two_pairs=float(means[2]), loss_initial=loss(target, B),
                         worst_direction_joint=float(min(row[1] for row in per_dir))))

    # Extra anisotropy within the tangent plane aliases a single frame.
    axis = np.array([2., -1., 1.])/np.sqrt(6)
    other = np.outer(axis, axis)
    m = pair_moment(other)
    true = other @ B - B*(B @ other @ B)
    estimates = [sum(p*SQ2*v for p, v in outcomes(m, meas)) for meas in (joint, opposite)]
    check(np.mean(estimates, axis=0), true)
    if not np.isfinite(errors).all():
        raise ValueError("nonfinite discrepancy")
    return dict(metrics=dict(max_identity_error=max(errors)), checks=len(errors), rows=rows,
                primary=next(row for row in rows if row["radius"] == settings["primary"]),
                commutator_frobenius=incompatibility,
                one_frame_bias=float(np.linalg.norm(estimates[0]-true)),
                paired_frame_bias=float(np.linalg.norm(np.mean(estimates, axis=0)-true)))


if __name__ == "__main__":
    job = json.load(sys.stdin)
    if job["cell"]["id"] != "single_step":
        raise ValueError("unexpected cell")
    print(json.dumps(evaluate(job["settings"]), allow_nan=False))
