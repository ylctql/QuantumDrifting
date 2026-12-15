"""NATIVE-042. Deterministic channel identities, no shots or training."""
import json
import sys

import numpy as np


I, I3 = np.eye(2), np.eye(3)
X, Y, Z = I3
SIGMA = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
SINGLET = np.array([0, 1, -1, 0]) / np.sqrt(2)
TRIPLET = np.stack([np.kron(p, I) @ SINGLET for p in SIGMA], axis=1)
SWAPS = [np.eye(8).reshape(2, 2, 2, 8).swapaxes(0, j).reshape(8, 8) for j in (1, 2)]


def unit(v):
    return v / np.linalg.norm(v)


def projector(v):
    return np.outer(v, v.conj())


def spin(b):
    return np.tensordot(b, SIGMA, axes=1)


def rho(b):
    return (I + spin(b)) / 2


def pair(axis):
    return sum(np.kron(rho(a), rho(a)) for a in (axis, -axis)) / 2


def sources():
    phi = (1 + np.sqrt(5)) / 2
    axes = [np.roll(unit(np.array([0., s, phi])), j) for j in range(3) for s in (-1, 1)]
    ensembles = [[(1., a)] for a in axes]
    ensembles += [[(1/3, a) for a in I3],
                  [(7/12, unit(X+Z)), (1/12, unit(X-Z)), (1/3, Y)],
                  [(.5, X), (.5, unit(X+Y))]]
    data = [(sum(w * projector(a) for w, a in src), sum(w * pair(a) for w, a in src))
            for src in ensembles]
    return axes, data


def gates(d, h):
    # h = -1 means equal angles (P), +1 means opposite (Q).
    c, s = 1 / np.sqrt(1+d), np.sqrt(d/(1+d))
    u = (c*np.eye(8) + 1j*h*s*SWAPS[1]) @ (c*np.eye(8) - 1j*s*SWAPS[0])
    incoherent = [(c*c*np.eye(8)), c*s*SWAPS[0], c*s*SWAPS[1], s*s*SWAPS[1] @ SWAPS[0]]
    return u, incoherent


def output(b, program, ops):
    init = np.kron(rho(b), program)
    joint = sum(k @ init @ k.conj().T for k in ops)
    state = joint.reshape(2, 4, 2, 4).trace(axis1=1, axis2=3)
    return state, np.einsum("ij,kji->k", state, SIGMA).real


def choi_block(u):
    # Input order is student, program. Project input program onto the triplet.
    v = (u @ np.kron(I, TRIPLET)).reshape(2, 4, 2, 3)
    coeff = np.einsum("keij,lik->ejl", v, SIGMA) / 2
    coeff = coeff.reshape(4, 9)
    return coeff.T @ coeff.conj()


def measure_first(program, axes, h, q):
    # Six-axis real POVM, with conditional pi rotations or identity.
    result = np.zeros((3, 3))
    for a in axes:
        prob = (TRIPLET @ a).conj() @ program @ (TRIPLET @ a) / 2
        rotation = -projector(a) if h < 0 else 2*projector(a) - I3
        result += prob.real * ((1-q)*I3 + q*rotation)
    return result


def simulate_readout(e, d, h, check):
    """Return effective + effect on both systems (the pair is measured first)."""
    x = unit(np.cross(e, I3[np.argmin(np.abs(e))]))
    y = np.cross(e, x)
    r = 1. if h < 0 else np.sqrt(2/(1+2*d))
    a = (1+d)**-2
    choices = [(projector(e+r*t) / 4, a*((1+2*h*d)*e + 2*h*d/r*t))
               for t in (x, -x, y, -y)]
    choices.append(((1-r*r/2)*(I3-projector(e)), a*(1+2*d)*e if h < 0 else 0*e))
    total = np.zeros((4, 4), complex)
    effect = np.zeros((8, 8), complex)
    for j, (f, v) in enumerate(choices):
        f4 = TRIPLET @ f @ TRIPLET.conj().T
        if j == 4:
            f4 += projector(SINGLET)
        check(min(0., np.linalg.eigvalsh(f4)[0]), 0.)
        check(max(0., np.linalg.norm(v)-1), 0.)
        total += f4
        effect += np.kron(rho(v), f4)
    check(total, np.eye(4))
    return effect


def retention(axes, matrices):
    along = np.mean([a @ m @ a for a, m in zip(axes, matrices)])
    across = (np.mean(np.trace(matrices, axis1=1, axis2=2)) - along) / 2
    return np.array([along, across])


def witness(values):
    lp, hp, lq, hq = np.concatenate(values)
    return (21*lp - 18*hp - 9*lq + 12*hq)/60 - .1


def writeback(tilted, d, step, check):
    def student(t):
        c, s = np.cos(t), np.sin(t)
        return np.array([[c, 0, s], [c, 1, s]/np.sqrt(2)])

    def loss(t):
        b = student(t)
        return .5*np.linalg.norm(tilted[0] - b.T @ b / 2)**2

    b = student(0.)
    jac = (student(step)-student(-step)) / (2*step)
    q = (pair(b[0])+pair(b[1]))/2
    rp = np.array([output(a, tilted[1], [gates(d, -1)[0]])[1] for a in b])
    rq = np.array([output(a, q, [gates(d, 1)[0]])[1] for a in b])
    delta = np.sum(jac * (rp+rq))/4
    derivative = (loss(step)-loss(-step))/(2*step)
    kappa = d/(2*(1+d)**2)
    check(delta, -kappa*derivative/2)
    if delta*derivative >= 0:
        raise ValueError("shared update did not descend")
    for a in b:
        match = sum(output(a, q, [gates(d, h)[0]])[1] for h in (-1, 1))/2
        check(match, (1+d)**-2 * a)
    bad = (output(Z, pair(X), [gates(d, -1)[0]])[1]
           + output(Z, pair(Z), [gates(d, 1)[0]])[1])/2
    check((I3-projector(Z)) @ bad, 0.)
    return dict(loss=loss(0), derivative=derivative, delta=delta, rate=delta*derivative)


def evaluate(settings):
    errors = []

    def check(actual, target):
        errors.append(float(np.max(np.abs(np.asarray(actual)-target))))

    axes, data = sources()
    read_axes = [X, Y, Z, unit(2*X-Y+3*Z)]
    students = [*I3, *(-I3), unit(X+2*Y-Z)]
    check(TRIPLET.conj().T @ TRIPLET, I3)
    check(sum(projector(a) for a in axes), 2*I3)
    omega = I3.ravel()
    swap3 = np.eye(9).reshape(3, 3, 9).swapaxes(0, 1).reshape(9, 9)
    w = (swap3 + projector(omega))/2 - np.eye(9)/3
    check(np.linalg.eigvalsh(w), [-5/6]*3+[1/6]*5+[5/3])
    check(sum(np.kron(projector(a), projector(a)) for a in axes)/6,
          (np.eye(9)+swap3+projector(omega))/15)
    for t, program in data:
        check(TRIPLET.conj().T @ program @ TRIPLET, (I3-t)/2)

    rows = []
    copies_checked = 0
    for d in settings["tan_sq"]:
        g, k = (1+d)**-2, d/(2*(1+d)**2)
        collision, classical = [], []
        for h in (-1, 1):
            u, incoherent = gates(d, h)
            check(u.conj().T @ u, np.eye(8))
            block = choi_block(u)
            check(min(0., np.linalg.eigvalsh(block)[0]), 0.)
            check(np.trace(block @ w)/-5, -2*h*k)
            check(1-4*np.trace(block)/9, g*(1+2*h*d/3))
            q = (1-g) if h < 0 else (1-g)/2
            effects = [simulate_readout(e, d, h, check) for e in read_axes]
            motions, benchmarks = [], []
            for t, program in data:
                responses = []
                for b in students:
                    state, moved = output(b, program, [u])
                    check(state, rho(moved))
                    check(min(0., np.linalg.eigvalsh(state)[0]), 0.)
                    check(moved, g*(I3 + h*d*(I3-t)) @ b)
                    check(output(b, program, incoherent)[1], g*b)
                    check(output(b, np.eye(4)/4, [u])[1], g*b)
                    responses.append(moved)
                    full = np.kron(rho(b), program)
                    for e, f in zip(read_axes, effects):
                        p = np.trace(f @ full)
                        check(p, np.trace(rho(e) @ state))
                        check(np.clip(p.real, 0, 1), p)
                        copies_checked += 1
                motion = (np.array(responses[:3])-responses[3:6]).T/2
                baseline = measure_first(program, axes, h, q)
                check(baseline, (1-4*q/3)*I3 - h*(1-g)/5*(t-I3/3))
                motions.append(motion)
                benchmarks.append(baseline)
            collision.append(retention(axes, motions[:6]))
            classical.append(retention(axes, benchmarks[:6]))
            if h == -1:
                attraction = motions
            else:
                for n, (t, _) in enumerate(data):
                    for m, (ref, _) in enumerate(data):
                        check((attraction[n]+motions[m])/2, g*I3+k*(t-ref))
        gap = witness(collision)
        check(gap, k-(1-g)/10)
        check(witness(classical), 0.)
        check(np.dot(np.concatenate(collision), [1, 2, 1, 2])/6, g)
        check(np.dot(np.concatenate(classical), [1, 2, 1, 2])/6, g)
        row = dict(d=d, g=g, kappa=k, ceiling=(1-g)/4, classical_kappa=(1-g)/10,
                   collision=np.concatenate(collision).tolist(),
                   classical=np.concatenate(classical).tolist(),
                   witness=gap, classical_witness=witness(classical))
        if d > 0:
            obs = (np.kron(spin(X), spin(Z)) + np.kron(spin(Z), spin(X)))/2
            isotropic = data[6][1]
            eig = np.linalg.eigvalsh(obs)
            check(eig, [-1, 0, 0, 1])
            check(np.trace(obs @ isotropic), 0.)
            direct_var = np.trace(obs @ obs @ isotropic).real
            check(direct_var, 2/3)
            p = np.trace(rho(X) @ output(Z, isotropic, [gates(d, -1)[0]])[0]).real
            check(p, .5)
            coll_var = 4*p*(1-p)/(2*k)**2
            row.update(direct_var=direct_var, collision_var=coll_var, ratio=coll_var/direct_var)
        rows.append(row)
    main = next(row for row in rows if row["d"] == settings["main"])
    check(main["witness"], 1/20)
    check(main["ratio"], 128/3)
    shared = writeback(data[7], settings["main"], settings["step"], check)
    if not np.isfinite(errors).all():
        raise ValueError("nonfinite residual")
    return dict(metrics=dict(max_identity_error=max(errors), witness=main["witness"]),
                checks=len(errors), binary_distributions=copies_checked, rows=rows, shared=shared)


if __name__ == "__main__":
    job = json.load(sys.stdin)
    if job["cell"]["id"] != "channel":
        raise ValueError("unknown cell")
    print(json.dumps(evaluate(job["settings"]), allow_nan=False))
