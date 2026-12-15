"""NATIVE-043. Exact cubature of one decision from two fixed quantum packets."""
from itertools import product
import json
import sys

import numpy as np

from collision_output import I3, SINGLET, TRIPLET, pair, projector, rho, sources, spin, unit

I16 = np.eye(16)


def swap(i, j):
    return I16.reshape(2, 2, 2, 2, 16).swapaxes(i, j).reshape(16, 16)


def pulse(i, angle):
    return np.cos(angle)*I16 - 1j*np.sin(angle)*swap(i, 2)


def rotations(axes):
    for n, s in product(axes, (-1, 1)):
        b = s*n
        x = unit(np.cross(b, I3[np.argmin(abs(b))]))
        y = np.cross(b, x)
        for e in (x, -x, y, -y):
            yield b, e


def loss(t, u):
    return np.linalg.norm(t-projector(u))**2/2


def strategies(check):
    # Wires A1,A2,B,E. No access to the frame or teacher axis here.
    bell = [projector(v) for v in [*TRIPLET.T, SINGLET]]
    same = sum(np.kron(f, f) for f in bell[:3])
    cross = swap(0, 2) @ swap(1, 3)
    two = pulse(1, np.pi/4) @ pulse(0, np.pi/4)
    a = np.arctan(1/np.sqrt(2))
    three = pulse(0, a) @ pulse(1, np.pi/2-a) @ pulse(0, a)
    sym = (swap(0, 1)+swap(0, 2)+swap(1, 2))/3
    support = (I16 + swap(0, 1))/2
    check(sym @ sym, sym)
    check(three @ support, np.exp(-1j*(np.pi/2+a))*(2*sym-I16) @ support)
    ops = {"separable": 2*same-I16,
           "two": two.conj().T @ swap(2, 3) @ two,
           "three": three.conj().T @ swap(2, 3) @ three,
           "joint": cross}
    for op in ops.values():
        check(op, op.conj().T)
        check(op @ op, I16)
    return ops


def evaluate(settings):
    errors = []

    def check(actual, expected):
        errors.append(float(np.max(np.abs(np.asarray(actual)-expected))))

    axes, _ = sources()
    frames = list(rotations(axes))
    ops = strategies(check)
    span = np.kron(TRIPLET, TRIPLET)
    omega = I3.ravel()
    flip = np.eye(9).reshape(3, 3, 9).swapaxes(0, 1).reshape(9, 9)
    w = (flip+projector(omega))/2 - np.eye(9)/3
    isotropic = sum(pair(a) for a in I3)/3
    total = len(axes)*len(frames)
    check(total, 288)
    rows = []
    for weight in settings["weights"]:
        k = np.zeros((16, 16), complex)
        even = np.zeros_like(k)
        before = 0.
        after = dict.fromkeys([*ops, "known_frame"], 0.)
        for n in axes:
            teacher = weight*pair(n)+(1-weight)*isotropic
            t = weight*projector(n)+(1-weight)*I3/3
            for b, e in frames:
                packet = np.kron(teacher, np.kron(rho(b), rho(e)))
                k += packet*(b @ t @ e)/total
                even += packet*(e @ t @ e - b @ t @ b)/total
                before += loss(t, b)/total
                losses = [loss(t, b*np.cos(alpha)+e*np.sin(alpha))
                          for alpha in (np.pi/4, -np.pi/4)]
                values = {name: np.trace(packet @ op) for name, op in ops.items()}
                privileged = (np.kron(spin(b), spin(e))+np.kron(spin(e), spin(b)))/2
                values["known_frame"] = np.trace(teacher @ privileged)
                for name, mean in values.items():
                    p = (1+mean)/2
                    check(p, np.clip(p.real, 0, 1))
                    after[name] += (p.real*losses[0]+(1-p.real)*losses[1])/total
        check(k, weight**2 * span @ w @ span.conj().T / 300)
        check(even, 0.)
        gains = {name: before - score for name, score in after.items()}
        check(before, (1+weight**2)/3)
        for name, ideal in {"separable": 1/75, "two": 1/120, "three": 2/135,
                            "joint": 1/60, "known_frame": 1/15}.items():
            check(gains[name], ideal*weight**2)
            if name in ops:
                check(gains[name], np.trace(k @ ops[name]))
        optimum = np.abs(np.linalg.eigvalsh(k)).sum()
        check(optimum, gains["joint"])
        rows.append(dict(weight=weight, nodes=total, before=before, after=after,
                         gains=gains, trace_norm=optimum))
    gains = next(row for row in rows if row["weight"] == 1)["gains"]
    if not np.isfinite(errors).all():
        raise ValueError("nonfinite residual")
    return dict(metrics=dict(max_error=max(errors),
                             over_separable=gains["three"]-gains["separable"],
                             below_joint=gains["joint"]-gains["three"]),
                checks=len(errors), rows=rows)


if __name__ == "__main__":
    job = json.load(sys.stdin)
    if job["cell"]["id"] != "decision":
        raise ValueError("unexpected cell")
    print(json.dumps(evaluate(job["settings"]), allow_nan=False))
