"""NATIVE-038. Deterministic identities, not sampled training trajectories."""
import json
import sys

import numpy as np

I = np.eye(2)
PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
EX, EY, EZ = np.eye(3)


def rho(r):
    return (I + np.einsum("j,jab->ab", r, PAULI)) / 2


def bloch(a):
    return np.trace(PAULI @ a, axis1=1, axis2=2).real


def choi(u):
    ket = u.reshape(-1) / np.sqrt(len(u))
    return np.outer(ket, ket.conj())


def comm(a, b):
    return a @ b - b @ a


def gradient(a, x):
    return a @ x + x @ a - 2 * np.trace(a @ x) * x


def derivative(a, x, v):
    return a @ v + v @ a - 2 * (np.trace(a @ v) * x + np.trace(a @ x) * v)


def fidelity(a, b):
    return float(np.trace(a @ b).real)


def probe(x, y, z, sign):
    r = np.eye(len(x)) + (sign * 1j - 1) * x
    f = fidelity(y, r @ z @ r.conj().T)
    if not -1e-12 <= f <= 1 + 1e-12:
        raise ValueError("invalid probability")
    return f


def evaluate(settings):
    errors = []

    def check(a, b):
        errors.append(float(np.max(np.abs(np.asarray(a) - b))))

    def triple(x, y, z):
        b = np.trace(x @ y @ z)
        chi = float(4 * b.imag)
        plus, minus = [probe(x, y, z, s) for s in (1, -1)]
        check(chi, plus - minus)
        check(chi, np.trace(x @ (-2j * comm(y, z))))
        c = comm(comm(y, z), x)
        check(c, derivative(y, x, gradient(z, x)) - derivative(z, x, gradient(y, x)))
        return dict(real=float(b.real), chi=chi, plus=plus, minus=minus,
                    variance_times_N_balanced=2 * (plus * (1 - plus) + minus * (1 - minus)),
                    variance_times_N_cycle=16 - chi**2)

    x = rho(EZ)
    y = rho((np.sqrt(3) * EX + EZ) / 2)
    mirror = []
    for sign in (1, -1):
        z = rho(sign * EY)
        data = triple(x, y, z)
        pairs = [fidelity(x, y), fidelity(y, z), fidelity(z, x)]
        check(pairs, [.75, .5, .5])
        check(data["chi"], sign * np.sqrt(3) / 2)
        # Both tangent vectors use the unit-sphere metric on the Bloch ball.
        dot = float(bloch(gradient(y-z, x)) @ bloch(gradient(-2j * comm(y, z), x)) / 2)
        check(dot, -sign * np.sqrt(3) / 4)
        mirror.append(dict(data, pairs=pairs, gradient_dot=dot))

    u = (I + 1j * PAULI[0]) / np.sqrt(2)
    v = (I + 1j * PAULI[1]) / np.sqrt(2)
    qubit = triple(choi(I), choi(u), choi(v))
    check(qubit["chi"], 0)
    u4 = np.diag([1, 1, 1, 1j])
    two_qubits = triple(choi(np.eye(4)), choi(u4), choi(u4.conj()))
    check(two_qubits["chi"], .75)
    mixed = triple(x, rho(.6 * EX), rho(.4 * EY))
    check(mixed["chi"], .24)
    check((rho(EX) + rho(-EX)) / 2, (rho(EY) + rho(-EY)) / 2)
    second_gap = float(np.linalg.norm(sum(np.kron(rho(r), rho(r)) for r in (EX, -EX))
                                      - sum(np.kron(rho(r), rho(r)) for r in (EY, -EY))) / 2)
    check(second_gap, 1 / np.sqrt(2))

    w, lam = settings["weight"], settings["exponent"]
    a = 1 - w
    p = a * EX - w * EZ
    teacher = rho(p)
    rows = {}
    segments = settings["segments"]
    for j, theta in enumerate(np.linspace(-np.pi, np.pi, segments + 1)):
        sn, cs = np.sin(theta), np.cos(theta)
        r, tangent = sn * EX + cs * EZ, cs * EX - sn * EZ
        q = a * EX + w * r
        query, student = rho(r), rho(q)
        data = triple(query, teacher, student)
        check(data["chi"], 0)
        c = bloch(comm(comm(teacher, student), query)) @ tangent
        d = bloch(gradient(teacher - student, query)) @ tangent
        check(c, w * a * (1 + cs) + w**2 * sn)
        check(d, w * sn)
        check(np.sum((p-q)**2), 2 * w**2 * (1 + cs))
        # Freeze the student reference r when differentiating both kernels.
        def side(active):
            weights = np.array([a, w]) * np.exp(lam * (np.array([EX, active]) @ r - 1) / 2)
            raw = lam / 2 * (weights @ (np.array([EX, active]) @ tangent))
            return raw, raw / sum(weights), sum(weights)

        gp, vp, hp = side(-EZ)
        gq, vq, hq = side(r)
        # Coupling entry t = mass from movable branch to -z, endpoints 0,w.
        straight, cross = w * (1 + cs) / 2, w * (2 - sn) / 2
        if j == segments // 2:
            check([c, d, gp - gq, straight - cross], [2*w*a, 0, 0, 0])
            check(vp - vq, lam/2 * (a/(a+w*np.exp(-lam/2)) - a/(a+w*np.exp(lam/2))))
            axis = q[2]*EX - q[0]*EZ
            second = float(axis @ axis)
            check(axis @ p, c)
            moments = dict(mean=float(c), known_q_second=second,
                           known_q_variance=second-float(c)**2,
                           known_q_probability_positive=float((1+c/np.sqrt(second))/2),
                           independent_random_pair_variance=4-float(c)**2,
                           ideal_rejection_teacher_calls=float(1 + lam / hp))
        if j in (segments // 4, segments // 2, 3 * segments // 4, segments):
            rows[str(j)] = dict(theta=float(theta), chi=data["chi"], C=float(c), D=float(d),
                                kernel_mmd=float(gp-gq), direct=float(vp-vq), hP=float(hp),
                                hQ=float(hq), OT_endpoints=[float(straight), float(cross)],
                                active_infidelity=float((1+cs)/2),
                                d_active_along_C=float(-sn*c/2))
    if not np.isfinite(errors).all():
        raise ArithmeticError("nonfinite identity")
    return dict(metrics=dict(max_identity_error=max(errors)), checks=len(errors),
                mirror=mirror, mixed=mixed, choi_one=qubit, choi_two=two_qubits,
                second_moment_gap=second_gap, angles=rows, kickoff=moments)


if __name__ == "__main__":
    job = json.load(sys.stdin)
    if job["cell"]["id"] != "geometry":
        raise ValueError("unexpected cell")
    print(json.dumps(evaluate(job["settings"]), allow_nan=False))
