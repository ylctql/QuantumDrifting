"""NATIVE-045: exchange-only coupling of two symmetric triples, and a
Bayes-risk witness against any strategy that first consumes a cross Bell pair.
All integrals are deterministic. Set small BLAS operations to one thread.
"""
import os
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

from functools import lru_cache
from itertools import combinations, permutations, product
from math import comb, factorial
import json
import sys

import numpy as np

from collision_output import SIGMA, SINGLET, TRIPLET

DELTA = np.pi/6
BRANCH = np.arange(3)*2*np.pi/3
I64 = np.eye(64)
DIMS = np.arange(1, 8, 2)
SIGNS = np.array([1., -1.])
PERMS = np.array(list(permutations(range(3))))
CROSS = [(0, 3), (1, 4), (2, 5)]


def tensor(*matrices):
    result = matrices[0]
    for m in matrices[1:]:
        result = np.kron(result, m)
    return result


def trine(phase, copies):
    out = 0.
    for angle in BRANCH+phase:
        v = np.array([np.cos(angle/2), np.sin(angle/2)])
        ket = tensor(*([v]*copies))
        out += np.outer(ket, ket)/3
    return out


@lru_cache(None)
def swap(i, j):
    return I64.reshape(*([2]*6), 64).swapaxes(i, j).reshape(64, 64)


def sectors(check):
    sym_a = (swap(0, 1)+swap(1, 2)+swap(0, 2))/3
    sym_b = (swap(3, 4)+swap(4, 5)+swap(3, 5))/3
    support = sym_a @ sym_b
    j2 = sum(swap(i, j) for i, j in combinations(range(6), 2)) - 3*I64
    ps = []
    for eig in (0, 2, 6, 12):
        p = support
        for other in (0, 2, 6, 12):
            if eig != other:
                p = p @ ((j2 - other*I64)/(eig-other))
        check(p, p.T)
        check(p @ p, p)
        ps.append(p)
    check(np.trace(ps, axis1=1, axis2=2), DIMS)
    check(sum(ps), support)
    return np.array(ps), sym_a


def analytic(x):
    """Probability of total spin given squared overlap x."""
    return np.array([
        (2*j+1)*36/(factorial(3-j)*factorial(4+j)) * (1-x)**(3-j)
        * sum(comb(j, k)**2*x**k for k in range(j+1))
        for j in range(4)])


def haar_average(packets):
    # Six spins have integer weights -3,...,3. Exact azimuthal averages
    # dephase Hamming weights. The remaining integrals have degree <= 6.
    h = np.array([i.bit_count() for i in range(64)])
    mask = h[:, None] == h[None, :]
    out = np.zeros_like(packets)
    nodes, weights = np.polynomial.legendre.leggauss(4)
    for z, w in zip(nodes, weights):
        c, s = np.sqrt((1+z)/2), np.sqrt((1-z)/2)
        u = tensor(*([np.array([[c, -s], [s, c]])]*6))
        out += (w/2)*(u @ (mask*packets) @ u.T)*mask
    return out


def distributions(offset, ps, check):
    packets = np.array([tensor(trine(s*DELTA, 3), trine(offset, 3)) for s in SIGNS])
    probs = np.einsum('jab,sba->sj', ps, packets)
    predicted = np.array([
        np.mean([analytic(np.cos((s*DELTA-offset+theta)/2)**2) for theta in BRANCH], axis=0)
        for s in SIGNS])
    check(probs, predicted)
    check(probs.sum(axis=1), 1.)
    check(haar_average(packets), np.einsum("sj,jab->sab", probs/DIMS, ps))
    return probs


def bound(probs, ps, check):
    p = probs.mean(axis=0)
    m = SIGNS @ probs / (2*p)
    check(m, np.array([-1/10, 1/14, -1/34, 1/294]))
    parts = []
    for i, j, h in [(0, 2, 2/9), (1, 3, (6+4*np.sqrt(6))/45)]:
        for frac in (0., .1, .5, 1.):
            for n in [*np.eye(3), np.ones(3)/np.sqrt(3)]:
                v = np.sqrt(1-frac)*SINGLET + 1j*np.sqrt(frac)*(TRIPLET @ n)
                check(np.trace(v.reshape(2, 2) @ v.reshape(2, 2).conj().T), 1.)
                check(v.reshape(2, 2) @ v.reshape(2, 2).conj().T, np.eye(2)/2)
                f = np.kron(np.outer(v, v.conj()), np.eye(16))
                f = swap(1, 3) @ f @ swap(1, 3)
                norm = np.linalg.svd(ps[i] @ f @ ps[j], compute_uv=False).sum()
                check(norm, frac*h)
        overlap = 3*h/np.sqrt(DIMS[i]*DIMS[j])
        gap = (3/64)*p[i]*p[j]/(p[i]+p[j])*(m[i]-m[j])**2*overlap**2
        parts.append(dict(pair=[i, j], h=h, overlap=overlap, gap=gap))
    return parts


def phases():
    lo, hi = .6, 2.
    for _ in range(54):
        u = (lo+hi)/2
        if 25*u**3 - 40*u**2 - 176*u + 144 > 0:
            lo = u
        else:
            hi = u
    theta, phi = np.arccos(1-u/2), np.arccos(1-6/(5*u))
    t = np.arccos(.25)
    return {"direct": [], "seven": [(t, t)], "fourteen": [(theta, phi), (phi, theta)]}


def network(rounds, sym_a, check):
    u = I64.astype(complex)
    pulses = []
    for angle, phase in rounds:
        def pulse(i, j, x):
            pulses.append([i, j, float(x)])
            return np.cos(x)*I64 - 1j*np.sin(x)*swap(i, j)

        for i, j in CROSS:
            u = pulse(i, j, angle/4) @ u
        # arctan(t) + arctan(2t) = -phase/2
        y = np.tan(-phase/2)
        t = 2*y/(3+np.sqrt(9+8*y*y))
        a, b = np.arctan(t), np.arctan(2*t)
        r = I64
        for i, j, x in [(0, 1, a), (1, 2, b), (0, 1, a), (0, 2, b)]:
            r = pulse(i, j, x) @ r
        check(r, I64+(np.exp(1j*phase)-1)*sym_a)
        u = r @ u
    check(u.conj().T @ u, I64)
    return u, pulses


def bell_table(u, ps, check):
    # Columns of V are three Bell states per outcome in physical wire order.
    one = np.column_stack((TRIPLET, SINGLET))
    v = tensor(one, one, one).reshape(*([2]*6), 64)
    v = v.transpose(0, 2, 4, 1, 3, 5, 6).reshape(64, 64)
    k = np.array([row.count(3) for row in product(range(4), repeat=3)])
    read = v.conj().T @ u
    table = np.einsum("ya,jab,yb->jy", read, ps, read.conj(), optimize=True)/DIMS[:, None]
    check(table.imag, 0.)
    check(table.sum(axis=1), 1.)
    check(min(table.real.min(), 0.), 0.)
    return np.maximum(table.real, 0.), k


def deployment(probs, check):
    weights = probs.mean(axis=0)
    keep = weights > 1e-14
    check(weights.sum(), 1.)
    check(probs.min() if probs.min() < 0 else 0., 0.)
    check(probs[:, ~keep].sum(), 0.)
    m = (SIGNS @ probs[:, keep])/(2*weights[keep])
    alpha = np.arctan2(m*np.sin(DELTA), np.cos(DELTA))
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
    check(sum(moments), 0.)
    return dict(gain=float(gain), loss=score, mean_alpha=moments,
                angle_min=float(min(alpha)), angle_max=float(max(alpha)),
                sign_accuracy=float(np.max(probs, axis=0).sum()/2),
                mmd3_opt_gain=float(weights[keep] @ abs(m)/16))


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
    ideal = deployment(probs, check)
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
                          count=deployment(full @ count, check), parity=parity, noise=noise)
    if not np.isfinite(errors).all():
        raise ValueError("nonfinite residual")
    return dict(checks=len(errors), sectors=probs.tolist(), ideal=ideal, certificates=parts,
                ceiling=ceiling, rows=rows, seven_margin=rows["seven"]["count"]["gain"]-ceiling,
                metrics=dict(max_error=max(errors), mislabel=max(0., mislabel),
                             over_adaptive_ceiling=rows["fourteen"]["count"]["gain"]-ceiling))


if __name__ == "__main__":
    job = json.load(sys.stdin)
    if job["cell"]["id"] != "trine":
        raise ValueError("unknown cell")
    print(json.dumps(evaluate(job["settings"]), allow_nan=False))
