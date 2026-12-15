"""NATIVE-049: reciprocity test after centering the two program qubits."""
from mixture_collision import I, X, Z, J, N, SIGMA, SWAP, ENCODE, moments, trace_tail
import numpy as np
import json
import sys
from functools import lru_cache
from itertools import product, permutations


def evaluate(cfg):
    errors = []

    def check(a, b):
        errors.append(float(np.max(np.abs(np.asarray(a)-b))))

    t, keep = cfg["t"], cfg["retain"]
    beta = 1/np.sqrt(2)
    omega, lam = 2*beta/3, beta/15
    a = I-omega*J
    probe = (I+beta*(X+Z))/2
    u = (np.eye(4)-1j*SWAP)/np.sqrt(2)
    c = np.kron(I, SWAP) @ np.kron(u, I)
    c = c @ c
    offset, scale = np.array([beta/4, 0.]), 3/20
    zero = np.zeros(2)
    pts = np.array([-t*I[0], zero, t*I[0]])
    grid = np.vstack([pts, N, t*I[1], -t*I[1]])
    bound = omega+2*lam
    step = 1/(1+bound**2)
    contract = bound*np.sqrt(step)

    def theory(d):
        return a @ d + lam*d[1]*(J@d)

    def jac(d):
        return a + lam*(d[1]*J+np.outer(J@d, I[1]))

    @lru_cache(None)
    def physical(mt, qt):
        m, q = np.array(mt), np.array(qt)
        rho = trace_tail(ENCODE @ moments(m)[2] @ ENCODE.T, 4)
        local = (I-np.einsum("i,ijk->jk", q, SIGMA[:2]))/2
        if np.linalg.eigvalsh(local).min() < -1e-12:
            raise ValueError("invalid local state")
        options = [(keep, rho), (1-keep, local)]
        law = []
        for (p, r), (w, s) in product(options, repeat=2):
            state = np.kron(probe, np.kron(r, s))
            out = trace_tail(c @ state @ c.conj().T, 4)
            for i, h in product(range(2), [-1, 1]):
                prob = np.trace((I+h*SIGMA[i]) @ out).real/4
                law.append((p*w*prob, (2*h*I[i]-offset)/scale))
        # Same access, skip replacements and subtract q from both raw estimators.
        sep = []
        for i, h, k in product(range(2), [-1, 1], [-1, 1]):
            p = np.trace((I+h*SIGMA[i]) @ rho).real/4
            w = np.trace((I+k*SIGMA[1]) @ rho).real/2
            z = (a+lam*(4*k-q[1])*J) @ (8*h*I[i]-q)
            sep.append((p*w, z))

        def stats(items):
            check(sum(p for p, _ in items), 1.)
            check(min(0., min(p for p, _ in items)), 0.)
            mean = sum(p*v for p, v in items)
            check(mean, theory(m-q))
            return mean, sum(p*((v-mean)@(v-mean)) for p, v in items)
        x, r = stats(law)
        _, s = stats(sep)
        return x, r, s

    def field(m, q):
        return physical(tuple(m), tuple(q))[0]

    def derivative(m, q):
        h = t/2
        return np.array([(field(m+h*e, q)-field(m-h*e, q))/(2*h) for e in I]).T

    def cycle(fun):
        det = np.array([[np.linalg.det(fun(m, q)) for q in pts] for m in pts])
        ratios = [det[j, i]/det[i, j] for i, j in [(0, 1), (1, 2), (0, 2)]]
        return dict(determinants=det.tolist(), ratios=ratios,
                    gap=abs(ratios[0]*ratios[1]-ratios[2]))

    obs = cycle(derivative)
    old = cycle(lambda m, q: a+beta/12*(m[1]*J+np.outer(J@m, I[1])))
    linear = cycle(lambda m, q: a)
    check([old["gap"], linear["gap"]], 0.)
    z = lam*t/(1+omega**2)
    reverse = cycle(lambda m, q: derivative(q, m))
    reverse_expected = 4*z**3/((1+z)**2*(1+2*z))
    check(reverse["gap"], reverse_expected)
    check(obs["gap"], 4*z**3/((1-z)**2*(1-2*z)))
    check(abs(obs["gap"]-reverse_expected), 2.76787692836e-7)
    check(np.array(reverse["ratios"])*obs["ratios"], 1.)
    for m, q in product(pts, repeat=2):
        check(derivative(m, q), jac(m-q))
    # Coefficient constraints for B*jac(d) to be symmetric for every d.
    matrices = [a, np.array([[0., 0.], [0., 1.]]), np.array([[0., -2.], [1., 0.]])]
    eq = np.array([[x[0, 1]-x[1, 0] for x in np.eye(4).reshape(4, 2, 2) @ mat]
                   for mat in matrices])
    b = np.array([[1., 0.], [-omega, -2.]])
    check(np.linalg.matrix_rank(eq), 3)
    check(eq @ b.ravel(), 0.)
    check(np.linalg.det(b @ a), -2*(1+omega**2))
    for m, q in permutations(grid, 2):
        d, v = m-q, field(m, q)
        check(d@v, d@d)
        check(max(0., np.linalg.norm(d-step*v)-contract*np.linalg.norm(d)), 0.)
    _, risk, sep = physical(tuple(zero), tuple(zero))
    check([risk, sep], [(4-offset@offset)/scale**2, 64*(1+omega**2+16*lam**2)])
    if not np.isfinite(errors).all():
        raise ValueError("nonfinite")
    return dict(metrics=dict(cycle_gap=obs["gap"], reverse_gap=reverse["gap"], min_det=np.min(obs["determinants"]),
                             max_error=max(errors), contract=contract),
                omega=omega, lam=lam, step=step, checks=len(errors), pairs=physical.cache_info().currsize,
                observed=obs, reverse=reverse, before_centering=old, linear=linear,
                saddle_det=np.linalg.det(b @ a), center_trace_variance=dict(probe=risk, separate=sep))


if __name__ == "__main__":
    job = json.load(sys.stdin)
    if job["cell"]["id"] != "centered":
        raise ValueError("unknown cell")
    print(json.dumps(evaluate(job["settings"]), allow_nan=False))
