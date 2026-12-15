"""NATIVE-069. Exact two-parameter ensemble control, no training samples."""
import itertools
import json
import os
import sys

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np


PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
I = np.eye(2)
Z = np.array([0., 0., 1.])


def frame(angle):
    axis = np.array([1., 2., -2.]) / 3
    skew = np.cross(axis, np.eye(3)).T
    return np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)


def u(p):
    return np.array([np.cos(p), np.sin(p), 0.])


def branch(p, q):
    return np.cos(q) * Z + np.sin(q) * u(p + np.pi / 2)


def ensemble(p, q, r, rotation):
    offset = np.sqrt(1 - r*r) * branch(p, q)
    return np.array([rotation @ (r * u(p) + sign * offset) for sign in (-1, 1)])


def density(v):
    return (I + np.einsum("k,kij->ij", v, PAULI)) / 2


def moments(points):
    a, b = map(density, points)
    mean = (a + b) / 2
    return np.kron(mean, mean), (np.kron(a, a) + np.kron(b, b)) / 2


def commutator_field(student, teacher, p, rotation):
    bracket = student @ teacher - teacher @ student
    components = []
    for axis in (Z, -u(p)):
        h = density(rotation @ axis) - I / 2
        generator = np.kron(h, I) + np.kron(I, h)
        components.append(-2j * np.trace(generator @ bracket))
    return np.array(components)


def fidelity(a, b):
    return (1 + a @ b.T) / 2


def mmd_squared(a, b, order):
    def kernel(x, y):
        return np.mean(fidelity(x, y)**order)
    return kernel(a, a) + kernel(b, b) - 2 * kernel(a, b)


def swap_field(teacher, p, q, r, rotation):
    # Two SWAP signs are independent conditional on *both* branch draws.
    # Shift the shared parameters before drawing the student's sign.
    def cross(dp, dq):
        student = ensemble(p + dp, q + dq, r, rotation)
        return np.mean(fidelity(teacher, student)**2)

    # The p derivative contains harmonics 1 and 2. The q derivative
    # has only harmonic 2 after averaging the equally likely signs.
    a = np.pi / 4
    dp = cross(a, 0) - cross(-a, 0)
    dp += (1 - np.sqrt(2)) / 2 * (cross(2*a, 0) - cross(-2*a, 0))
    dq = cross(0, a) - cross(0, -a)
    return 2 * np.array([dp, dq])


def quadratures(teacher, p, q, rotation):
    probes = np.array([rotation @ branch(p, q + t)
                       for t in (np.pi / 4, -np.pi / 4, 0, np.pi / 2)])
    f = fidelity(teacher, probes)
    # Same probe in both comparisons. Change the teacher access only.
    replay = (f**2).mean(axis=0)
    fresh = f.mean(axis=0)**2
    return np.array([x[::2] - x[1::2] for x in (replay, fresh)])


def check(settings):
    r = settings["radius"]
    s2 = 1 - r*r
    errors = {}
    peaks = np.zeros(2)
    counts = {"pairs": 0, "blind_cases": 0, "matched_cases": 0}
    examples = {}

    def compare(name, value, reference):
        error = float(np.max(np.abs(value - reference)))
        if not np.isfinite(error):
            raise ValueError(name)
        errors[name] = max(error, errors.get(name, 0.))

    keys = ("teacher_mean_deg", "teacher_branch_deg", "student_mean_offset_deg",
            "branch_error_deg", "frame_rad")
    for md, bd, offset, error, angle in itertools.product(*(settings[k] for k in keys)):
        m, beta, p, q = np.deg2rad([md, bd, md + offset, bd - error])
        rot = frame(angle)
        teacher = ensemble(m, beta, r, rot)
        student = ensemble(p, q, r, rot)
        fresh_t, t = moments(teacher)
        fresh_s, s = moments(student)
        field = commutator_field(s, t, p, rot)
        k2 = mmd_squared(teacher, student, 2)
        compare("moment_kernel", np.linalg.norm(t - s)**2, k2)
        compare("two_component_swap", field, swap_field(teacher, p, q, r, rot))
        peaks = np.maximum(peaks, np.abs(field))
        counts["pairs"] += 1
        if offset != 0:
            continue

        delta = beta - q
        compare("fresh_inputs", fresh_t, fresh_s)
        compare("first_kernel", mmd_squared(teacher, student, 1), 0.)
        f = fidelity(teacher, student)
        loss = 1 - max(np.trace(f), np.trace(f[:, ::-1])) / 2
        compare("pair_loss", loss, s2 * (1 - abs(np.cos(delta))) / 2)
        compare("aligned_kernel", k2, 2 * loss * (s2 - loss))
        replay, fresh = quadratures(teacher, p, q, rot)
        compare("fresh_probes", fresh, 0.)
        compare("replay_probes", replay, s2 / 4 * np.array([np.sin(2*delta), np.cos(2*delta)]))
        compare("aligned_shape_field", field[1], 2*s2 * replay[0])
        if abs(error) in (0, 90):
            blind = abs(error) == 90
            name = "blind" if blind else "matched"
            counts[name + "_cases"] += 1
            compare("stationary", field, 0.)
            compare("stationary_scores", np.array([loss, k2, replay[1]]),
                    [.48, .4608, -.24] if blind else [0., 0., .24])
            examples.setdefault(name, {"pair_loss": float(loss), "mmd_f2_squared": float(k2),
                                       "replay": replay.tolist(), "fresh": fresh.tolist()})

    metrics = {**counts, "max_error": max(errors.values()),
               "mean_signal_max": float(peaks[0]), "branch_signal_max": float(peaks[1])}
    return {"metrics": metrics, "residuals": errors, "examples": examples}


if __name__ == "__main__":
    print(json.dumps(check(json.load(sys.stdin)["settings"]), allow_nan=False))
