"""NATIVE-031: fresh event sources, paid Bell bits, shared two-layer A4 updates."""
import math
import numpy as np
from numba import njit

from scale_chain import overlap, distance, models, rng_for


@njit(cache=True)
def site_success(x, y, n, i):
    """||Tr_i(X†Y)||_F²/(2d), no dense 2^n matrices. Open chain, exactly two layers.

    Trace out i by summing the 8 spin paths (a,b,c) through X1, Y1 and
    the relative second diagonal. In the squared norm the common outer
    unitaries cancel. Each adjacent site contributes a normalized SU(2)
    Gram matrix, averaged over the next spin beyond it if present.
    """
    h = 3*n-1
    weight = np.empty(8, np.complex128)
    gram = np.ones((8, 8))
    cs = np.cos((y[i]-x[i])/2)
    sn = -1j*np.sin((y[i]-x[i])/2)
    cx, sx = np.cos(x[h+i]/2), 1j*np.sin(x[h+i]/2)
    cy, sy = np.cos(y[h+i]/2), -1j*np.sin(y[h+i]/2)
    for k in range(8):
        a, b, c = 1-2*(k & 1), 1-2*((k >> 1) & 1), 1-2*(k >> 2)
        phase = a*x[n+i]-b*y[n+i]+c*(x[h+n+i]-y[h+n+i])
        weight[k] = ((cs if a == b else sn)*(cx if a == c else sx)
                     *(cy if b == c else sy)*np.exp(.5j*phase))
    u = np.empty(8, np.complex128)
    v = np.empty(8, np.complex128)
    for direction in (-1, 1):
        j = i+direction
        if j < 0 or j >= n:
            continue
        edge = 2*n+min(i, j)
        ext = j+direction
        outer = 0.
        if 0 <= ext < n:
            e = h+2*n+min(j, ext)
            outer = y[e]-x[e]
        left = np.exp(.5j*x[edge])
        right = np.exp(-.5j*y[edge])
        cx, sx = np.cos(x[h+j]/2), 1j*np.sin(x[h+j]/2)
        cy, sy = np.cos(y[h+j]/2), -1j*np.sin(y[h+j]/2)
        local = np.zeros((8, 8))
        signs = 1 if outer == 0 else 2
        for s in range(signs):
            for z in range(2):
                phi = y[h+n+j]-x[h+n+j]+(1-2*z)*(y[h+edge]-x[h+edge])+(1-2*s)*outer
                r = np.exp(-.5j*phi)
                aa = cx*cy*r+sx*sy*r.conjugate()
                ab = cx*sy*r+sx*cy*r.conjugate()
                for k in range(4*z, 4*z+4):
                    l = left.conjugate() if k & 1 else left
                    t = right.conjugate() if k & 2 else right
                    u[k], v[k] = l*aa*t, l*ab*t.conjugate()
            for k in range(8):
                for m in range(k):
                    local[k, m] += (u[k]*u[m].conjugate()+v[k]*v[m].conjugate()).real
        for k in range(8):
            for m in range(k):
                gram[k, m] *= local[k, m]/signs
    total = 0.
    for k in range(8):
        total += (weight[k]*weight[k].conjugate()).real
        for m in range(k):
            total += 2*(weight[k]*weight[m].conjugate()).real*gram[k, m]
    return min(1., max(0., total/4))


@njit(cache=True)
def region(n, col):
    layer, k = divmod(col, 3*n-1)
    i = k % n
    return max(0, i-layer), min(n, i+1+int(k >= 2*n)+layer)


@njit(cache=True)
def born(x, y, n, lo, hi):
    if hi == 0:
        return overlap(x, y, n)
    return sum_sites(x, y, n, lo, hi)/(hi-lo)


@njit(cache=True)
def sum_sites(x, y, n, lo, hi):
    p = 0.
    for i in range(lo, hi):
        p += site_success(x, y, n, i)
    return p


FIELDS = ("screen", "shifts", "handles", "rejected", "retry", "over_cap", "zero", "peak", "accepted")
SCREEN, SHIFTS, HANDLES, REJECT, RETRY, OVER, ZERO, PEAK, ACCEPT = range(len(FIELDS))


@njit(cache=True)
def latent(gen, z):
    z[0] = .5
    for k in range(1, 4):
        z[k] = np.cos(np.pi*gen.random())*np.sqrt(2.)/2


@njit(cache=True)
def angles(z, weights, dest):
    for j in range(len(dest)):
        dest[j] = (z[0]*weights[0,j]+z[1]*weights[1,j]+
                   z[2]*weights[2,j]+z[3]*weights[3,j])


@njit(cache=True)
def read_bits(x, y, n, lo, hi, shots, bits):
    # With a fresh uniform site for every shot, the count is Binomial(shots, mean p).
    if not shots:
        return 0
    prob = born(x, y, n, lo, hi)
    hits = 0
    for _ in range(shots):
        hits += int(bits.random() < prob)
    return hits


@njit(cache=True)
def side(source, query, n, col, local, alpha, bank, proposals, coins, bits, left, bill, out):
    """No probabilities leave the simulated device. Fresh handles, Poisson replay cap 120+8."""
    z = np.empty(4)
    y = np.empty(6*n-2)
    lo, hi = region(n, col) if local else (0, 0)
    for row in range(8):
        x = query[row].copy()
        delta = 0.
        for slot in range(4):
            for j in range(1, 513):
                if left == 0:
                    return -1
                bill[HANDLES] += 1
                bill[RETRY] += int(j > 1)
                latent(bank, z)
                angles(z, source, y)
                k = proposals.poisson(2.)
                ok = False
                if k > 120:
                    bill[OVER] += 1
                else:
                    used = min(left, k)
                    bill[SCREEN] += used
                    bill[PEAK] = max(bill[PEAK], used)
                    left -= used
                    hits = read_bits(x, y, n, 0, n if local else 0, used, bits)
                    if used < k:
                        return -1
                    ok = hits == k
                if ok:
                    for sign in (1, -1):
                        x[col] = query[row, col]+sign*np.pi/2
                        used = min(left, 4)
                        left -= used
                        bill[SHIFTS] += used
                        bill[PEAK] = max(bill[PEAK], k+used+(4 if sign < 0 else 0))
                        delta += sign*read_bits(x, y, n, lo, hi, used, bits)
                        if used < 4:
                            return -1
                    x[col] = query[row,col]
                    bill[ACCEPT] += 1
                    break
                bill[REJECT] += 1
                if alpha == 0 or (alpha < 1 and coins.random() >= (j-1+alpha)/j):
                    bill[ZERO] += 1
                    break
            else:
                raise RuntimeError("512 attempts exhausted")
        # Local estimator |S|/n times the common scale n of NATIVE-030.
        out[row] = delta*(hi-lo if local else 1)/16
    return left


@njit(cache=True, nogil=True)
def step(teacher, student, n, col, local, alpha, latent_rng, p_rng, q_rng,
         proposals, coins, bits, left, bills):
    design = np.empty((8, 4))
    query = np.empty((8, 6*n-2))
    for row in range(8):
        latent(latent_rng, design[row])
        angles(design[row], student, query[row])
    p, q = np.zeros(8), np.zeros(8)
    left = side(teacher, query, n, col, local, alpha, p_rng, proposals, coins, bits, left, bills[0], p)
    if left >= 0:
        left = side(student, query, n, col, local, alpha, q_rng, proposals, coins, bits, left, bills[1], q)
    grad = np.zeros(4)
    for k in range(4):
        for i in range(8):
            grad[k] += design[i,k]*(p[i]-q[i])/8
    return left, grad


@njit(cache=True, nogil=True)
def heldout(a, b, n, within):
    return 1-distance(a, b, n, within)


class Panels:
    def __init__(self, root, n, tid, size):
        teacher, model = models((root, n, tid), n)
        self.n = n
        self.data = []
        for j in range(2):
            a = teacher.draw(rng_for(root,n,tid,61,j), size)
            x = model.design(rng_for(root,n,tid,62,j), size)
            self.data.append((a, x, heldout(a, a, n, True)))

    def score(self, weights):
        result = []
        for a, x, A in self.data:
            b = x @ weights
            B = heldout(b, b, self.n, True)
            C = heldout(a, b, self.n, False)
            D = A+B-2*C
            result.append(dict(A=A, B=B, C=C, D=D, R=D/(A+B)))
        return result


def train(cfg, key):
    n, tid, rep, mode, a = key
    root = cfg["seed"]
    teacher, _ = models((root, n, tid), n)
    seed = (root, n, tid, 91, rep)
    _, model = models(seed, n)
    w = model.weights
    first, second = np.zeros_like(w), np.zeros_like(w)
    perm = rng_for(*seed, 2)
    streams = [rng_for(*seed, i) for i in range(3, 9)]
    counts = np.zeros((2, len(FIELDS)), np.int64)
    targets = {kind: list(reversed(cfg[kind])) for kind in ("total", "steps", "teacher")}
    path = {k: [] for k in targets}
    limit = cfg["total"][-1]
    left, t, width = limit, 0, w.shape[1]
    while True:
        before = counts.copy()
        p0 = int(before[0, SCREEN]+before[0, SHIFTS])
        if t % width == 0:
            order = perm.permutation(width)
        col = int(order[t % width])
        rem, g = step(teacher.weights, w, n, col, mode == "local", float(a),
                      *streams, left, counts)
        spent = limit-left
        used = limit-max(0, rem)
        p1 = int(counts[0, SCREEN]+counts[0, SHIFTS])
        # Inspect each threshold BEFORE committing the update that would exceed it.
        # Teacher side is billed first. Count the prefix of the unfinished step.
        for kind, edge in (("total", used), ("teacher", p1), ("steps", t+1)):
            stack = targets[kind]
            while stack and stack[-1] < edge:
                cap = stack.pop()
                tail = cap-spent if kind == "total" else cap-p0 if kind == "teacher" else 0
                path[kind].append(dict(cap=cap, updates=t, weights=w.tolist(),
                    paid=charge(before,n), tail=tail, teacher_charged=p0+min(tail,p1-p0)))
        if rem < 0:
            break
        first[:, col] = .9*first[:, col]+.1*g
        second[:, col] = .999*second[:, col]+.001*g*g
        age = t//width+1
        w[:, col] += cfg["rate"]*(first[:, col]/(1-.9**age))/(np.sqrt(second[:, col]/(1-.999**age))+1e-8)
        left, t = rem, t+1
        if not left:
            break
    actual = charge(counts, n)
    if targets["total"] != [limit]:
        raise ValueError("Unresolved budget")
    paid = actual if not left else charge(before, n)
    path["total"].append(dict(cap=limit, updates=t, weights=w.tolist(), paid=paid,
        tail=limit-paid["inverse"], teacher_charged=actual["teacher"]))
    # Secondary thresholds that cannot be observed are never silently extrapolated.
    return dict(points=path, executed=actual, missing={k: v[::-1] for k,v in targets.items()
                                                     if k != "total" and v})


def evaluate(cfg, key, state):
    # Independent global panels. No model selection or early stopping.
    panels = Panels(cfg["seed"], key[0], key[1], cfg["panel"])
    for path in state["points"].values():
        for point in path:
            point["panels"] = panels.score(np.array(point["weights"]))
    return state


def charge(counts, n):
    p, q = [dict(zip(FIELDS, map(int, r))) for r in counts]
    a, b = (s["screen"]+s["shifts"] for s in (p,q))
    return dict(P=p, Q=q, teacher=a, student=b, inverse=a+b, teacher_cx=4*(n-1)*a,
                student_cx=4*(n-1)*(a+2*b), bell_cx=2*n*(a+b))
