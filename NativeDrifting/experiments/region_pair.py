"""NATIVE-032: two repeated Ising layers, identical one-site laws, different coupling."""
import numpy as np
from numba import njit
import local_drift as d
from local_drift import (SCREEN, SHIFTS, HANDLES, REJECT, RETRY, OVER, ZERO, PEAK,
                         ACCEPT, rng_for, region, site_success, latent, angles, read_bits)
from shared_circuits import features


def teachers(root, n, tid):
    """Return the two hidden source matrices. Only the emulator and scorer use them."""
    p, _ = d.models((root, n, tid), n)
    w = p.weights.copy()
    k = (n-2)//2
    for j in range(3*n-1):
        i = j % n
        end = i+int(j >= 2*n)
        if end >= k and i < n-k:
            w[1, j::3*n-1] = 0.
    other = w.copy()
    for j in range(3*n-1):
        if j % n >= n-k:
            other[1, j::3*n-1] *= -1.
    return w, other


@njit(cache=True)
def fixed_site(source, query, n, col, alpha, bank, proposals, picks, bits, left, bill):
    """Negative control: one site per slot, fixed even across rejected proposals."""
    out = np.zeros(8)
    y, z = np.empty(6*n-2), np.empty(4)
    lo, hi = region(n, col)
    for row in range(8):
        x = query[row].copy()
        delta = 0
        for _ in range(4):
            i = picks.integers(lo, hi)
            for j in range(512):
                if not left:
                    return -1, out
                bill[HANDLES] += 1
                bill[RETRY] += int(j > 0)
                latent(bank, z)
                angles(z, source, y)
                k = proposals.poisson(2.)
                if k > 120:
                    bill[OVER] += 1
                else:
                    used = min(left, k)
                    bill[SCREEN] += used
                    left -= used
                    bill[PEAK] = max(bill[PEAK], used)
                    count = read_bits(x, y, n, i, i+1, used, bits)
                    if used < k:
                        return -1, out
                    if count == k:
                        for sign in (1, -1):
                            x[col] = query[row, col]+sign*np.pi/2
                            used = min(left, 4)
                            bill[SHIFTS] += used
                            bill[PEAK] = max(bill[PEAK], k+used+(4 if sign < 0 else 0))
                            left -= used
                            delta += sign*read_bits(x, y, n, i, i+1, used, bits)
                            if used < 4:
                                return -1, out
                        bill[ACCEPT] += 1
                        x[col] = query[row, col]
                        break
                bill[REJECT] += 1
                if alpha == 0:
                    bill[ZERO] += 1
                    break
            else:
                raise RuntimeError("512 attempts exhausted")
        out[row] = delta*(hi-lo)/16
    return left, out


@njit(cache=True, nogil=True)
def site_step(teacher, student, n, col, alpha, z, p, q, prop, picks, bits, left, bills):
    design, query = np.empty((8,4)), np.empty((8,6*n-2))
    for r in range(8):
        latent(z, design[r])
        angles(design[r], student, query[r])
    left, a = fixed_site(teacher, query, n, col, alpha, p, prop, picks, bits, left, bills[0])
    grad = np.zeros(4)
    if left >= 0:
        left, b = fixed_site(student, query, n, col, alpha, q, prop, picks, bits, left, bills[1])
        for k in range(4):
            for r in range(8):
                grad[k] += design[r,k]*(a[r]-b[r])/8
    return left, grad


def train(cfg, key):
    n, tid, sign, mode, a = key
    seed = (cfg["seed"], n, tid)
    teacher = teachers(*seed)[sign]
    w = d.models((*seed, 91), n)[1].weights
    perm = rng_for(*seed, 93)
    streams = [rng_for(*seed, 94)] + [rng_for(*seed, 95, sign, i) for i in range(5)]
    first, second = np.zeros_like(w), np.zeros_like(w)
    counts = np.zeros((2, len(d.FIELDS)), np.int64)
    limit = left = cfg["total"][-1]
    path, t = [], 0
    width = w.shape[1]

    def point(cap, paid):
        tail = cap-paid["inverse"]
        return dict(cap=cap, updates=t, weights=w.tolist(), paid=paid, tail=tail,
                    teacher_charged=min(paid["teacher"]+tail, int(counts[0, :2].sum())))

    while left:
        if t % width == 0:
            order = perm.permutation(width)
        j = int(order[t % width])
        before = counts.copy()
        args = (teacher, w, n, j)
        rest = (float(a), *streams, left, counts)
        if mode == "site":
            rem, g = site_step(*args, *rest)
        else:
            rem, g = d.step(*args, mode == "local", *rest)
        while cfg["total"][len(path)] < limit-max(0, rem):
            path.append(point(cfg["total"][len(path)], d.charge(before, n)))
        if rem < 0:
            break
        first[:, j] = .9*first[:, j]+.1*g
        second[:, j] = .999*second[:, j]+.001*g*g
        age = t//width+1
        w[:, j] += cfg["rate"]*(first[:, j]/(1-.9**age))/(np.sqrt(second[:, j]/(1-.999**age))+1e-8)
        left, t = rem, t+1
    actual = d.charge(counts, n)
    path.append(point(limit, d.charge(before, n) if left else actual))
    return dict(points=dict(total=path, steps=[], teacher=[]), executed=actual,
                missing=dict(steps=[], teacher=[]))


@njit(cache=True, nogil=True)
def probe(events, n):
    """Product of two RX response contrasts on the SAME latent draw, scorer only."""
    x = np.zeros(6*n-2)
    total = 0.
    for y in events:
        pair = 1.
        for i in (0, n-1):
            x[i] = np.pi/2
            high = site_success(x, y, n, i)
            x[i] = -np.pi/2
            low = site_success(x, y, n, i)
            x[i] = 0.
            pair *= high-low
        total += pair
    return total/len(events)


def score(cfg, key, state):
    n, tid, s, _, _ = key
    seed = (cfg["seed"], n, tid)
    teachers_w = teachers(*seed)

    def draws(size, index):
        return features(rng_for(*seed, 611, index).random((size, 3)), 4)

    def c(a, b, within=False):
        return d.heldout(a, b, n, within)

    banks = [[draws(cfg["panel"], j) @ w for w in teachers_w] for j in (0, 1)]
    a, b = banks
    state["gap"] = c(a[0], b[0])+c(a[1], b[1])-c(a[0], b[1])-c(a[1], b[0])
    for pt in state["points"]["total"]:
        pt["panels"] = []
    for j, pair in enumerate(banks):
        A = c(pair[s], pair[s], True)
        x = draws(cfg["panel"], j+2)
        for pt in state["points"]["total"]:
            model = x @ np.array(pt["weights"])
            B = c(model, model, True)
            C = c(pair[s], model)
            wrong = c(pair[1-s], model)
            D = A+B-2*C
            pt["panels"].append(dict(A=A, B=B, C=C, D=D, R=D/(A+B), wrong=wrong))
    final = np.array(state["points"]["total"][-1]["weights"])
    state["probe"] = [probe(draws(cfg["probe"], 4) @ teachers_w[s], n),
                      probe(draws(cfg["probe"], 5) @ final, n)]
    return state
