"""NATIVE-050. Finite-horizon adaptive singlet/triplet comparison.
The DP uses exact integer branch amplitudes and a certified square root interval.
The chosen trees are evaluated again by full six-qubit Kraus products.
"""
from trine_calibration import (DELTA, DIMS, I64, SIGNS, SINGLET, TRIPLET,
                               bell_table, deployment, distributions, network,
                               phases, sectors, swap, tensor)
from trine_exchange import CROSS
from functools import lru_cache
from itertools import combinations, product
from math import isqrt
import json
import sys
import numpy as np

PAIRS = list(combinations(range(6), 2))
ST = {e: ((I64+swap(*e))/2, (I64-swap(*e))/2) for e in PAIRS}
SECOND = [(0, 4), (1, 5), (2, 3)]


def law(kraus, ps):
    return np.einsum("ab,jba->j", kraus.T @ kraus, ps)/DIMS


@lru_cache(None)
def basis(pairs):
    single = np.column_stack((TRIPLET, SINGLET))
    v = tensor(single, single, single).reshape(*([2]*6), 64)
    order = np.argsort(np.array(pairs).ravel())
    return v.transpose(*order, 6).reshape(64, 64).conj().T


def report(paths, probs, check):
    costs, bells, cols = zip(*paths)
    table = np.array(cols).T
    check(min(0., table.min()), 0.)
    check(table.sum(axis=1), 1.)
    table = np.maximum(table, 0.)
    w = probs.mean(axis=0) @ table
    result = deployment(probs @ table, check)
    result.update(expected_st=float(w@costs), expected_bell=float(w@bells),
                  expected_by_sign=(probs @ table @ costs).tolist(),
                  worst_st=int(max(costs)), outcomes=int(sum(w > 1e-14)))
    return result


def optimize(probs, ps, cfg, check):
    # For |000111>, the projection into each supported spin sector at M=0
    # is rank one. Every SWAP and all ordered Kraus products commute with SU(2).
    ids = np.array([z for z in range(64) if z.bit_count() == 3])
    counts = np.array([(int(z) >> 3).bit_count() for z in ids])
    v0 = np.array([[3, -1, 1, -3], [9, -1, -1, 9],
                   [3, 1, -1, -3], [1, 1, 1, 1]], dtype=np.int16)[:, counts].T.copy()
    norms = (v0.astype(int)**2).sum(axis=0)
    check(norms, np.array([36, 180, 36, 20]))
    check(ps[:, ids][:, :, ids], np.einsum("ij,kj,j->jik", v0, v0, 1/norms))
    perm = np.array([swap(*pair)[ids][:, ids].argmax(axis=1) for pair in PAIRS])
    pri = np.array([50, 126, 170, 294])
    diff = np.array([-5, 9, -5, 1])
    check(probs*640, pri+SIGNS[:, None]*diff)
    wp, dp = pri*(180//norms), diff*(180//norms)
    bits = cfg["sqrt_bits"]
    first = PAIRS.index((0, 3))
    if cfg["max_dp"] > 5:
        raise ValueError("width and compute budget certified only through depth five")

    def children(v):
        swapped = v[perm]
        return v+swapped, v-swapped

    @lru_cache(None)
    def solve(key, depth):
        v = np.frombuffer(key, dtype=np.int16).reshape(20, 4)
        if depth == 0:
            z = (v.astype(np.int64)**2).sum(axis=0)
            w, d = int(z@wp), int(z@dp)
            return isqrt((3*w*w+d*d) << (2*bits)), -1
        plus, minus = children(v)
        return max((solve(p.tobytes(), depth-1)[0]+solve(m.tobytes(), depth-1)[0], i)
                   for i, (p, m) in enumerate(zip(plus, minus)))

    def tree(k, v, depth, root=False):
        if not depth:
            yield law(k, ps)
            return
        choice = first if root else solve(v.tobytes(), depth)[1]
        pair = PAIRS[choice]
        for test, side in zip(ST[pair], children(v)):
            yield from tree(test @ k, side[choice], depth-1)

    results = []
    for h in range(1, cfg["max_dp"]+1):
        score = sum(solve(side[first].tobytes(), h-1)[0] for side in children(v0))
        divisor = 640*180*4**h
        root3 = isqrt(3 << (2*bits))
        # Integer endpoints, outward-rounded rational conversion by one ulp.
        denom = 4*divisor*(1 << bits)
        low = np.nextafter((score-divisor*(root3+1))/denom, -np.inf)
        high = np.nextafter((score+2**h-divisor*root3)/denom, np.inf)
        paths = [(h, 0, p) for p in tree(I64, v0, h, True)]
        stats = report(paths, probs, check)
        check(max(0., low-stats["gain"], stats["gain"]-high), 0.)
        results.append(dict(limit=h, lower=low, upper=high, value=stats["gain"],
                            states=solve.cache_info().currsize))
    solve.cache_clear()
    return results


def matching(limit, ps, probs, check, extra=None):
    paths = []
    remaining = np.zeros(4)
    initial = np.zeros((4, 4))
    for bits in product([0, 1], repeat=3):
        k = I64
        for pair, sign in zip(CROSS, bits):
            k = ST[pair][sign] @ k
        n = sum(bits)
        initial[:, n] += law(k, ps)
        if n >= 2:
            paths.append((3, 0, law(k, ps)))
            continue
        if n == 0:
            matches = [SECOND, CROSS]
            sequence = (SECOND+CROSS)*2
        else:
            fixed = CROSS[bits.index(1)]
            (a, b), (c, d) = [e for e, x in zip(CROSS, bits) if not x]
            matches = [[(a, d), (c, b), fixed], [(a, b), (c, d), fixed]]
            sequence = [matches[j % 2][0] for j in range(6)]
        steps = limit-3 if extra is None else (extra if n else 0)
        for j in range(steps):
            trip, sing = ST[sequence[j]]
            hit = law(sing @ k, ps)
            check(np.delete(hit, 1-n), 0.)
            paths.append((4+j, 0, hit))
            k = trip @ k
        if extra is None:
            col = law(k, ps)
            remaining += col
            paths.append((3+steps, 0, col))
        else:
            read = basis(tuple(matches[steps % 2])) @ k
            table = np.einsum("ya,jab,yb->yj", read, ps, read.conj(), optimize=True)/DIMS
            check(table.imag, 0.)
            paths.extend((3+steps, 3, col) for col in table.real)
    check(initial, np.array([[0., .5, 0., .5], [1/6, 0., 5/6, 0.],
                             [0., 1., 0., 0.], [1., 0., 0., 0.]]))
    out = report(paths, probs, check)
    if extra is None:
        t = limit-3
        left = np.array([.5/4**t, (1/6, 7/72, 13/288)[t % 3]/16**(t//3), 1., 1.])
        check(remaining, left)
        compact = np.array([[1-left[0], 0., left[0], 0.], [0., 1-left[1], 0., left[1]],
                            [0., 0., 1., 0.], [0., 0., 0., 1.]])
        check(out["gain"], deployment(probs @ compact, check)["gain"])
        out.update(left=remaining.tolist(), limit=limit, initial=initial.tolist())
    else:
        out.update(extra=extra)
    return out


def evaluate(cfg):
    errors = []

    def check(a, b):
        errors.append(float(np.max(np.abs(np.asarray(a)-b))))

    ps, sym = sectors(check)
    probs = distributions(DELTA, ps, check)
    ideal = deployment(probs, check)
    ref = {}
    for name in ("seven", "fourteen"):
        u, pulses = network(phases()[name], sym, check)
        table, k = bell_table(u, ps, check)
        ref[name] = dict(full=deployment(probs @ table, check),
                         count=deployment(probs @ table @ np.eye(4)[k], check), pulses=len(pulses))
    check(ideal["gain"], ref["fourteen"]["full"]["gain"])
    target = ref["seven"]["full"]["gain"]
    dp = optimize(probs, ps, cfg, check)
    rows = [matching(h, ps, probs, check) for h in cfg["limits"]]
    hybrid = [matching(None, ps, probs, check, k) for k in cfg["hybrid"]]
    six = next(r for r in rows if r["limit"] == 6)
    for r in rows:
        check(r["sign_accuracy"], ideal["sign_accuracy"])
        check(r["mmd3_opt_gain"], ideal["mmd3_opt_gain"])
        check(max(0., r["gain"]-ideal["gain"]), 0.)
    if not np.isfinite(errors).all():
        raise ValueError("nonfinite residual")
    return dict(metrics=dict(max_error=max(errors), under_five=target-dp[-1]["upper"],
                             over_six=six["gain"]-target), checks=len(errors), ideal=ideal,
                reference=ref, optimal=dp, pure=rows, hybrid=hybrid)


if __name__ == "__main__":
    job = json.load(sys.stdin)
    if job["cell"]["id"] != "exchange":
        raise ValueError("unknown cell")
    print(json.dumps(evaluate(job["settings"]), allow_nan=False))
