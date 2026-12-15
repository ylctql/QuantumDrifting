"""NATIVE-052. Anonymous doublet, two programmable references and one bit."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import json
import sys
from fractions import Fraction as Q
from itertools import product, permutations
from math import comb
import numpy as np

from collision_output import I, SIGMA, X, Y, Z, rho, projector, SWAPS
from math import pi

ID = np.eye(8)
TB, TC = SWAPS
BC = TB @ TC @ TB
SYM = (TB+TC+BC)/3
ANGLE = np.arccos(1/3)/2


def gate(s, a):
    return np.cos(a)*ID - 1j*np.sin(a)*s


def axis(q):
    return X*np.cos(q)+Y*np.sin(q)


def branches(r, m):
    return r*axis(m)+np.array([-1, 1])[:, None]*np.sqrt(1-r*r)*Z


def loss(r, m, q):
    table = (1-branches(r, m) @ branches(r, q).T)/2
    return min(np.trace(table), np.trace(table[:, ::-1]))/2


def bit_law(r, h, beta):
    return (1-r*np.sin(h+beta))/3


def angles(r, beta, step):
    return step*(bit_law(r, 0, beta)-np.array([0., 1.]))


def decision(r, delta, law, check, action=None):
    check(law.sum(axis=1), 1.)
    check(min(0., law.min()), 0.)
    w = law.mean(axis=0)
    x = (law[0]-law[1])/2
    a, b = np.cos(delta), np.sin(delta)
    if action is None:
        action = np.arctan2(b*x, a*w)
    initial = loss(r, delta, 0)
    cost = [[loss(r, h, q) for q in action] for h in [delta, -delta]]
    risk = np.sum(law*cost)/2
    gain = initial-risk
    check(gain, r*r/2*(a*(w@np.cos(action)-1)+b*x@np.sin(action)))
    return dict(gain=gain, loss=risk, angles=action.tolist(), mean=(law @ action).tolist())


def bound(r, delta, trace, radius):
    a, b = np.cos(delta), np.sin(delta)
    factor = 2/(1+np.sqrt(1-(r*a*radius)**2))
    u2 = (r*b)**2*factor*trace
    return r*r/2*(np.hypot(a, b*np.sqrt(u2))-a)


def positivity(limit):
    # F(C,t) has bidegree <=(4,2). Convert rational interpolation nodes
    # to Bernstein form by exact Gaussian elimination; subdivide at 1/2.
    def polynomial(x, t, sign):
        d = 1-2*t
        z = d+sign*x*(1-d)
        a, b = 3-2*z, 9+2*z
        return 47*16*a*b - 100*(1-x*x)*(4*a*b+(5-4*d)*b+(13+12*d)*a)

    def convert(grid):
        n = len(grid)-1
        rows = []
        for i in range(n+1):
            x = Q(i, n)
            rows.append([comb(n, j)*x**j*(1-x)**(n-j) for j in range(n+1)]+list(grid[i]))
        for i in range(n+1):
            rows[i] = [x/rows[i][i] for x in rows[i]]
            for j in range(n+1):
                if i != j:
                    rows[j] = [x-rows[j][i]*y for x, y in zip(rows[j], rows[i])]
        return [row[n+1:] for row in rows]

    def bisect(a):
        left, right = [], []
        while a:
            left.append(a[0])
            right.append(a[-1])
            a = [[(x+y)/2 for x, y in zip(u, v)] for u, v in zip(a, a[1:])]
        return left, right[::-1]

    out = []
    for sign in (-1, 1):
        grid = [[polynomial(Q(i, 4), Q(j, 2), sign) for j in range(3)] for i in range(5)]
        patch = list(zip(*convert(list(zip(*convert(grid))))))
        stack, leaves = [(0, patch)], []
        while stack:
            depth, grid = stack.pop()
            floor = min(min(row) for row in grid)
            if floor > 0:
                leaves.append((depth, floor))
                continue
            if depth >= limit:
                raise ArithmeticError("Bernstein positivity not certified")
            for half in bisect(grid):
                for quarter in bisect(list(zip(*half))):
                    stack.append((depth+1, list(zip(*quarter))))
        out.append(dict(sign=sign, boxes=len(leaves), depth=max(i for i, _ in leaves),
                        lower=str(min(f for _, f in leaves))))
    return out


def rotation_checks(check):
    # Cube rotations reproduce the Haar moments needed through degree three.
    group = [np.eye(3)[list(p)]*s for p in permutations(range(3))
             for s in product([-1, 1], repeat=3) if np.linalg.det(np.eye(3)[list(p)]*s)>0]
    r = np.array(group)
    features = np.column_stack([np.ones(len(r)), np.sqrt(3)*r.reshape(len(r), 9)])
    check(features.T @ features/len(r), np.eye(10))
    compressed = features.T @ (r[:, 2, 2, None]*features)/len(r)
    spectrum = np.linalg.eigvalsh(compressed)
    check(spectrum, np.array([-1/np.sqrt(3), -.5, -.5, 0, 0, 0, 0, .5, .5, 1/np.sqrt(3)]))
    return group, spectrum


def two_st(check):
    # Independent Born-law tests with complex and entangled input programs.
    sig = sum(np.kron(p, p) for p in SIGMA)
    trials = 0
    for vec in [[1, 0, 0, 0], [0, 1, -1, 0], [0, 1, 1, 0], [1, 1j, 2, -1], [1, 0, 1j, 0]]:
        program = projector(vec/np.linalg.norm(vec))
        b = np.array([np.trace(program @ np.kron(p, I)).real for p in SIGMA])
        c = np.array([np.trace(program @ np.kron(I, p)).real for p in SIGMA])
        z = np.trace(sig @ program).real
        for n in [X, Y, Z, (X+Y-Z)/2]:
            state = np.kron(rho(n), program)
            for s, t in [(TB, TC), (TB, BC), (BC, TB), (BC, TC)]:
                first = (ID+s)/2
                second = (ID-t)/2
                effects = [ID-first, first @ second @ first, first @ (ID-second) @ first]
                obs = np.array([np.trace(state @ e) for e in effects])
                if s is TB:
                    pred = [(1-n@b)/4, (3-2*z+n@(b-2*c))/16, (9+2*z+n@(3*b+2*c))/16]
                else:
                    pred = [(1-z)/4, (3+z-2*n@(b+c))/16, (9+3*z+2*n@(b+c))/16]
                check(obs, pred)
                check((ID-first) @ second @ (ID-first), (ID-first)/4)
                trials += 1
    return trials


def repeat_st(r, delta, beta, check):
    # Parallel references. Repeated alternation identifies any residual spin 1/2.
    rows = []
    for h in range(1, 6):
        laws = []
        for sign in [1, -1]:
            b = axis(pi/2-beta)
            state = np.kron(rho(r*axis(sign*delta)), np.kron(rho(b), rho(b)))
            k, row = ID, []
            for j in range(h):
                swap = [TB, TC][j % 2]
                hit = (ID-swap) @ k/2
                row.append(np.trace(hit @ state @ hit.T).real)
                k = (ID+swap) @ k/2
            row.append(np.trace(k @ state @ k.T).real)
            check(sum(row[:-1]), (1-4.**(-h))*bit_law(r, sign*delta, beta))
            laws.append(row)
        stats = decision(r, delta, np.array(laws), check)
        rows.append(dict(tests=h, gain=stats["gain"]))
    return rows


def evaluate(cfg):
    err = []

    def check(a, b):
        err.append(float(np.max(np.abs(np.asarray(a)-b))))

    r, delta, beta, step, t = [cfg[k] for k in ("radius","delta","beta","step","spacing")]
    group, spectrum = rotation_checks(check)
    cert = positivity(cfg["max_subdivide"])
    trials = two_st(check)
    u = gate(BC, -ANGLE) @ gate(TB, ANGLE)
    support = (ID+BC)/2
    event = u.conj().T @ ((ID-TB)/2) @ u
    check(u @ u.conj().T, ID)
    check(support @ event @ support, support-SYM)
    action = angles(r, beta, step)
    kappa = step*r/3
    points = [0., t, -t, 2*t, -2*t, delta, -delta, pi, pi-2*beta, -pi+2*beta]
    for q, h in product([0., .71, 2.8], points):
        m = q+h
        check(loss(r, m, q), r*r*(1-np.cos(h))/2)
        for rot in group:
            b = rot @ axis(q+pi/2-beta)
            pair = np.kron(rho(b), rho(b))
            p = sum(np.trace(event @ np.kron(rho(rot @ a), pair)) for a in branches(r, m))/2
            check(p, bit_law(r, h, beta))
            v = (1-p)*action[0]+p*action[1]
            check(v, kappa*(np.sin(h+beta)-np.sin(beta)))
    first = np.array([bit_law(r, h, beta) for h in [delta, -delta]])
    law = np.stack([1-first, first], axis=1)
    result = decision(r, delta, law, check, action)
    free = decision(r, delta, law, check)
    tangent = np.array([bit_law(r, h, 0.) for h in [delta, -delta]])
    straight = decision(r, delta, np.stack([1-tangent, tangent], axis=1), check)
    dephased = []
    for h in [delta, -delta]:
        b = axis(pi/2-beta)
        state = np.kron(rho(r*axis(h)), np.kron(rho(b), rho(b)))
        for s in [TB, BC]:
            state = np.cos(ANGLE)**2*state+np.sin(ANGLE)**2*s @ state @ s
        p = np.trace((ID-TB) @ state).real/2
        dephased.append([1-p, p])
    incoherent = decision(r, delta, np.array(dephased), check)
    first_bound = bound(r, delta, 1/3, 1.)
    st_bound = bound(r, delta, .47, 1.)
    sep_bound = bound(r, delta, 1/3, 1/np.sqrt(3))
    check(max(0., incoherent["gain"]-first_bound), 0.)
    repeat = repeat_st(r, delta, beta, check)
    check(max(0., repeat[1]["gain"]-st_bound), 0.)
    flips = []
    for x in cfg["flip"]:
        noisy = (1-x)*law+x*law[:, ::-1]
        flips.append(dict(flip=x, gain=decision(r, delta, noisy, check, action)["gain"]))
    def speed(h):
        return (1-bit_law(r, h, beta))*action[0]+bit_law(r, h, beta)*action[1]
    def deriv(h):
        return (speed(h+pi/2)-speed(h-pi/2))/2
    def ratio(h):
        return deriv(h)/deriv(-h)
    check(speed(0), 0.)
    check(speed(pi-2*beta), 0.)
    check(deriv(t), kappa*np.cos(t+beta))
    gap = abs(ratio(t)**2-ratio(2*t))
    check(abs(speed(-pi+2*beta)), kappa*(np.sin(3*beta)+np.sin(beta)))
    if not np.isfinite(err).all():
        raise ArithmeticError("nonfinite residual")
    metrics = dict(max_error=max(err), cycle_gap=gap, contraction=1-kappa*np.cos(delta+beta),
                   certificate=1, sep_gap=result["gain"]-sep_bound, st_gap=result["gain"]-st_bound)
    return dict(metrics=metrics, checks=len(err), st_laws=trials, bernstein=cert,
                compression=spectrum.tolist(), angle=ANGLE, kappa=kappa, initial=loss(r, delta, 0),
                outcome=law.tolist(), actual=result, same_readout=free, tangent_free=straight,
                dephased=incoherent, flips=flips, repeated=repeat, reverse_zero=speed(-pi+2*beta),
                ratios=[ratio(t), ratio(2*t)], bounds=dict(sep=sep_bound, one=first_bound, two=st_bound))


if __name__ == "__main__":
    job = json.load(sys.stdin)
    if job["cell"]["id"] != "relative":
        raise ValueError("unknown cell")
    print(json.dumps(evaluate(job["settings"]), allow_nan=False))
