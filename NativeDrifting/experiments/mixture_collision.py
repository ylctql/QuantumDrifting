"""NATIVE-047. Exact expectations from the anonymous physical triples."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import itertools
import json
import sys
import numpy as np

I = np.eye(2)
X = np.array([[0, 1], [1, 0]])
Y = 1j*np.array([[0, -1], [1, 0]])
Z = np.diag([1, -1])
J = np.array([[0., -1.], [1., 0.]])
ANGLES = 2*np.pi*np.arange(3)/3
N = np.column_stack([np.cos(ANGLES), np.sin(ANGLES)])
SWAP = np.eye(4).reshape(2, 2, 4).swapaxes(0, 1).reshape(4, 4)
# Both CNOTs with control on the high bit.
ENCODE = np.eye(8)[[0, 1, 2, 3, 7, 6, 5, 4]]
SIGMA = np.array([X, Y, Z])


def trace_tail(rho, n):
    return rho.reshape(2, n, 2, n).trace(axis1=1, axis2=3)


def moments(m):
    p = (1+2*N@m)/3
    if p.min() < -1e-12:
        raise ValueError("invalid teacher")
    out = [np.zeros((2**i,)*2, complex) for i in (1, 2, 3)]
    for i, w in enumerate(p):
        for phase in ANGLES + ANGLES[i]/3:
            ket = np.array([1, np.exp(1j*phase)])/np.sqrt(2)
            rho = np.outer(ket, ket.conj())
            copy = rho
            for a in out:
                a += (w/3)*copy
                copy = np.kron(copy, rho)
    return out


def evaluate(cfg):
    residuals = []

    def check(a, b):
        residuals.append(float(np.max(np.abs(np.asarray(a)-b))))

    t, tilt, angle = cfg["t"], cfg["probe_tilt"], cfg["angle"]
    beta, z = np.sin(tilt), np.cos(tilt)
    probe = (I + beta*X + z*Z)/2
    omega, lam = 2*z/3, beta/12
    offset, scale = np.array([beta/4, 0.]), 3/16
    zero = np.zeros(2)
    base = moments(zero)
    u = np.cos(angle)*np.eye(4)-1j*np.sin(angle)*SWAP
    u01 = np.kron(u, I)
    flip = np.kron(I, SWAP)
    circuit = flip @ u01 @ flip @ u01
    check(circuit.conj().T @ circuit, np.eye(8))
    mu = 1-lam
    lipschitz = np.hypot(1, omega+lam)+lam
    step = mu/lipschitz**2
    contraction = np.sqrt(1-step*mu)

    def theory(m):
        return m + (-omega+lam*m[1])*(J@m)

    def bloch(rho):
        a = np.trace(SIGMA @ rho, axis1=1, axis2=2)
        check(a.imag, 0)
        return a.real

    def physical(m):
        data = moments(m)
        for a, b in zip(data[:2], base[:2]):
            check(a, b)
        check(np.linalg.norm(data[2]-base[2])**2, m@m/32)
        program = trace_tail(ENCODE @ data[2] @ ENCODE.T, 4)
        r = bloch(program)
        check(r, np.r_[m/4, 0.])
        state = np.kron(probe, np.kron(program, program))
        xy = bloch(trace_tail(circuit @ state @ circuit.conj().T, 4))[:2]
        # Single pulse and independent incoherent identity/swap controls.
        once = bloch(trace_tail(u01 @ state @ u01.conj().T, 4))[:2]
        check((once - 2*offset)*8, m-z*(J@m))
        incoherent = probe
        for _ in range(2):
            incoherent = (incoherent+program)/2
        check((bloch(incoherent)[:2]-offset)/scale, m)
        # Exact law of the random-axis readout, followed by separate-copy control.
        law = []
        separate = []
        for i, a in itertools.product(range(2), [1, -1]):
            law.append(((1+a*xy[i])/4, (2*a*I[i]-offset)/scale))
            for b in [1, -1]:
                prob = (1+a*r[i])*(1+b*r[1])/8
                v = (I+(-omega+lam*4*b)*J) @ (8*a*I[i])
                separate.append((prob, v))

        def stats(pairs):
            check(sum(w for w, _ in pairs), 1.)
            avg = sum(w*v for w, v in pairs)
            check(avg, theory(m))
            return avg, sum(w*((v-avg)@(v-avg)) for w, v in pairs)
        f, risk = stats(law)
        _, classical_risk = stats(separate)
        return f, [risk, classical_risk]

    center, risks = physical(zero)
    # MMD control: average independent two-axis estimates on the two programs.
    check(risks, [(4-offset@offset)/scale**2, 64*(1+omega**2+16*lam**2)])
    ends = np.array([[0., t], [0., -t]])
    responses = np.array([physical(p)[0]-center for p in ends])
    area = abs(np.linalg.det(responses))
    midpoint = np.linalg.norm(responses.mean(axis=0))
    check(area, 2*lam*t**3)
    check(midpoint, lam*t**2)
    roots = np.array([[-omega*t+lam*t*t, t], [omega*t+lam*t*t, -t]])
    for p in roots:
        check(physical(p)[0][0]-center[0], 0.)
    check(physical(roots.mean(axis=0))[0][0]-center[0], lam*t*t)
    grad = np.array([(physical(-t*v)[0]-physical(t*v)[0])/(2*t) for v in I]).T
    check(grad, -I+omega*J)
    spec = np.linalg.eigvals(grad)
    points = np.vstack([zero, N, ends, roots, roots.mean(axis=0)])
    fs = [physical(m)[0] for m in points]
    ratios = []
    for i, k in itertools.permutations(range(len(points)), 2):
        m, q = points[i], points[k]
        d = m-q
        v = fs[i]-fs[k]
        check(v, (I+(-omega+lam*m[1])*J+lam*np.outer(J@q, I[1])) @ d)
        ratio = np.linalg.norm(d-step*v)/np.linalg.norm(d)
        check(max(0., ratio-contraction), 0.)
        ratios.append(ratio)
    if not np.isfinite(residuals).all():
        raise ValueError("nonfinite residual")
    return dict(metrics=dict(area=area, midpoint=midpoint, imaginary=max(abs(spec.imag)),
                             contract=contraction, max_error=max(residuals)),
                omega=omega, lam=lam, scale=scale, step=step, mu=mu, lipschitz=lipschitz,
                jacobian=grad.tolist(), responses=responses.tolist(), slice_roots=roots.tolist(),
                matched_trace_variance=dict(probe=risks[0], separate=risks[1],
                                            mmd3_random_axis=32., mmd3_split_axes=32.),
                checks=len(residuals), max_unprojected_ratio=max(ratios))


if __name__ == "__main__":
    job = json.load(sys.stdin)
    if job["cell"]["id"] != "mixture":
        raise ValueError("unknown cell")
    print(json.dumps(evaluate(job["settings"]), allow_nan=False))
