"""NATIVE-030. Frozen generalized drift, sampled Bell bits and isolated score projections."""
import json
from math import exp, factorial
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from fair_training import kernel
from shared_training import screened_gradient, bell_success
from shared_circuits import circuits, rng_for
from scale_chain import models

MODES = ("global", "uniform", "cone")
COEFF = np.array([exp(-2)*2**k/factorial(k) for k in range(121)])
SCREEN = float(COEFF @ np.arange(121))


class BitSource:
    """Only opaque event handles and counts leave this finite empirical device."""
    def __init__(self, prob, seed, remaining):
        self._p = prob  # query x event x (screen, plus, minus)
        self._events, self._bits = (rng_for(*seed, i) for i in (1, 2))
        self.remaining = remaining
        self.rejections = self.opened = self.paid = self.peak = self.cut = 0

    def draw(self, side, count):
        self.opened += count
        return self._events.integers(self._p.shape[1], size=count), np.zeros(count, int)

    def read(self, side, handles, ix, query, shots, local):
        ids, used = handles
        k = np.broadcast_to(shots, len(ix))
        self.paid += int(k.sum())
        used[ix] += k  # all indices are distinct within each call
        self.peak = max(self.peak, int(used.max(initial=0)))
        if self.paid > self.remaining or self.peak > 128:
            raise RuntimeError(f"Resource limit: {self.paid} reads, peak {self.peak}")
        q, shift = np.divmod(query, 3)
        return self._bits.binomial(k, self._p[q, ids[ix], shift])

    def bill(self, slots):
        accepted = self.opened - self.rejections
        return dict(reads=self.paid, screen=self.paid-8*accepted, shifted=8*accepted,
                    handles=self.opened, rejected=self.rejections, peak=self.peak,
                    retried=self.opened-slots, emitted=accepted, zero_stop=slots-accepted,
                    over_limit=self.cut)


def sample(device, rows, alpha, seed, limit):
    screen, toss = (rng_for(*seed, i) for i in (3, 4))
    out = np.zeros(len(rows))
    current = np.arange(len(rows))
    for j in range(1, limit+1):
        handles = device.draw(0, len(current))
        k = screen.poisson(2, len(current))
        valid = np.flatnonzero(k <= 120)
        device.cut += len(k)-len(valid)
        q = 3*rows[current]
        hits = device.read(0, handles, valid, q[valid], k[valid], False)
        ok = valid[hits == k[valid]]
        if len(ok):
            p, m = (device.read(0, handles, ok, q[ok]+shift, 4, False) for shift in (1, 2))
            out[current[ok]] = (p-m)/4
        left = np.ones(len(k), bool)
        left[ok] = False
        current = current[left]
        device.rejections += len(current)
        if not len(current) or alpha == 0:
            return out
        if alpha < 1:
            current = current[toss.random(len(current)) < (j-1+alpha)/j]
            if not len(current):
                return out
    raise RuntimeError("Retry limit exceeded, do not keep only finished draws")


def original_check(p, seed, alpha, actual, bill):
    # Same event, screen and bit streams, independent of continuation coins.
    ref = BitSource(p, seed, bill["reads"])
    q = np.zeros(len(actual)//4, int)
    args = (ref, 0, q, (q+1, q+2), 4)
    rng = rng_for(*seed, 3)
    result = (kernel(*args, rng, "exp") if alpha == 0
              else screened_gradient(*args, False, rng))
    np.testing.assert_array_equal(result, actual.reshape(-1, 4).mean(1))
    if ref.bill(len(actual)) != bill:
        raise ArithmeticError("Legacy endpoint bill mismatch")


def moments(p, scale, alpha):
    f, hi, lo = p.transpose(2, 0, 1)
    w = np.polynomial.polynomial.polyval(f, COEFF)
    h = w.mean(1)
    z = (hi-lo)*scale
    second = z**2 + (hi*(1-hi)+lo*(1-lo))*scale**2/4
    g = (w*z).mean(1)
    mean = g/h**alpha
    var = (w*second).mean(1)/h**alpha - mean**2
    cost = (SCREEN+8*h)/h**alpha
    return h, g, mean, np.maximum(0., var), cost


def measured(p, scale, alpha, rows, seed, cfg, budget, check=False):
    source = BitSource(p, seed, budget["left"])
    raw = sample(source, rows, alpha, seed, cfg["max_attempts"])
    bill = source.bill(len(rows))
    if check and alpha in (0, 1):
        original_check(p, seed, alpha, raw, bill)
    budget["left"] -= bill["reads"]
    if (bill["emitted"]+bill["zero_stop"] != len(rows)
            or bill["rejected"] != bill["retried"]+bill["zero_stop"]
            or bill["screen"] < 0):
        raise ArithmeticError("Bill imbalance")
    return raw*scale, bill


def merge(rows):
    return {k: (max if k == "peak" else sum)(r[k] for r in rows) for k in rows[0]}


def controls(cfg, budget):
    def rx(phi):
        f = lambda a: np.cos((np.array(phi)-a)/2)**2
        return np.stack([f(t) for t in (0., np.pi/2, -np.pi/2)], axis=1)[None]

    # 029 §4.3. Positive marker query, three marker sites and one variable.
    def branch(t, mode):
        f = lambda a: np.cos((np.array([t, -t])-a)/2)**2
        local = lambda a: (np.array([3., 0.])+f(a))/4
        global_f = lambda a: np.array([1., 0.])*f(a)
        screen = global_f if mode == "global" else local
        shift = f if mode == "cone" else screen
        return np.stack([screen(0), shift(np.pi/2), shift(-np.pi/2)], axis=1)[None]

    pi = np.pi
    a, b = rx([pi/2]), rx([0]+[pi/3]*4)
    tests = [("flip", "global", a, b), ("null", "global", b, b),
             ("equal_h", "global", a, rx([-pi/2]))]
    for mode in MODES:
        for sign in (1, -1):
            tests.append(("corr+" if sign == 1 else "corr-", mode,
                          branch(sign*pi/12, mode), branch(0, mode)))
    rows = np.zeros(cfg["control_slots"], int)
    data = []
    for j, (name, mode, p, q) in enumerate(tests):
        scale = .25 if mode == "cone" else 1.
        for k, alpha in enumerate(cfg["alphas"]):
            sides = []
            for r, table in enumerate((p, q)):
                h, g, mean, var, cost = (float(v[0]) for v in moments(table, scale, alpha))
                est, bill = measured(table, scale, alpha, rows, (cfg["seed"], 0, j, k, r),
                                     cfg, budget, check=True)
                se = (var/len(rows))**.5
                sides.append(dict(h=h, g=g, expectation=mean, variance=var,
                                  mean=float(est.mean()), sample_var=float(est.var(ddof=1)),
                                  se=se, cost=cost, cost_error=abs(bill["reads"]/len(rows)/cost-1),
                                  bill=bill))
            x, y = sides
            se = (x["se"]**2+y["se"]**2)**.5
            v = x["expectation"]-y["expectation"]
            obs = x["mean"]-y["mean"]
            common = (x["g"]-y["g"])/(x["h"]*y["h"])**(alpha/2)
            need = name == "flip" or (mode == "cone" and alpha == .5)
            sign = -1 if name == "corr-" or (name == "flip" and alpha == 0) else 1
            passed = all(abs(s["mean"]-s["expectation"]) <= 6*s["se"]+1e-10
                         and s["cost_error"] <= .05 for s in sides)
            if need:
                passed &= sign*v > 0 and sign*obs > 5*se
            if name == "null":
                passed &= abs(v) < 1e-12
            if name == "equal_h":
                passed &= abs(common-v) < 1e-12
            data.append(dict(case=name, mode=mode, alpha=alpha, net=v, common=common,
                             measured=obs, se=se, passed=passed, P=x, Q=y))
    return data


def overlaps(x, y):
    return np.clip(abs(np.einsum("aij,bij->ab", x.conj(), y)/x.shape[-1])**2, 0., 1.)


def bell(x, y, n):
    rel = x.conj().swapaxes(-2, -1)[:, None] @ y[None, :]
    d = 2**n
    pairs = []
    for j in range(n):
        a, b = 2**j, 2**(n-1-j)
        t = rel.reshape(len(x), len(y), a, 2, b, a, 2, b)
        tr = t[:, :, :, 0, :, :, 0, :] + t[:, :, :, 1, :, :, 1, :]
        pairs.append(np.sum(abs(tr)**2, axis=(2, 3, 4, 5))/(2*d))
    return overlaps(x, y), np.clip(np.stack(pairs, axis=-1), 0., 1.)


def affected(n, gate):
    layer, k = divmod(gate, 3*n-1)
    first = k % n
    return np.arange(max(0, first-layer), min(n, first+1+(k >= 2*n)+layer))


def scoring(u, y, features, n, field=None):
    # Global evaluation uses fresh held-out latents. dB includes both Q arguments.
    x = circuits(u, n)
    mask = ~np.eye(len(x), dtype=bool)
    pp, qq, pq = overlaps(y, y)[mask], overlaps(x, x)[mask], overlaps(x, y)
    a, b, c = [float((1-np.sqrt(1-f)).mean()) for f in (pp, qq, pq)]
    d = a+b-2*c
    vals = np.array([c, -d, -d/(a+b)])
    if field is not None:
        return vals
    gv = []
    for step in np.eye(u.shape[1])*np.pi/2:
        lo, hi = (circuits(u+s*step, n) for s in (-1, 1))
        d_c = (overlaps(hi, y)-overlaps(lo, y))/(4*np.sqrt(1-pq))
        d_b = (overlaps(hi, x)-overlaps(lo, x))[mask]/(2*np.sqrt(1-qq))
        C = features.T @ d_c.mean(1)/len(u)
        B = features.T @ d_b.reshape(len(u), -1).mean(1)/len(u)
        D = B-2*C
        gv.append([C, -D, -D/(a+b)+d*B/(a+b)**2])
    return vals, np.array(gv).transpose(1, 0, 2)


def norm(x):
    return float(np.linalg.norm(x))


def cosine(x, y):
    return float(np.sum(x*y)/(norm(x)*norm(y))) if norm(x)*norm(y) else 0.


def one_teacher(cfg, n, index, budget):
    key = (cfg["seed"], n, index)
    P, Q = models(key, n)
    count, m, size = cfg["queries"], cfg["events"], cfg["panel"]
    X = Q.design(rng_for(*key, 10), count)
    u = X @ Q.weights
    y = circuits(np.vstack([src.draw(rng_for(*key, 11+i), m)
                            for i, src in enumerate((P, Q))]), n)
    qmat = circuits(u, n)
    f, local = bell(qmat, y, n)
    err = max(abs(bell_success(qmat, y[:count], True) -
                  np.diag(local.mean(2)[:, :count])).max(), 0.)
    panel = Q.design(rng_for(*key, 21), size)
    test_u = panel @ Q.weights
    test_y = circuits(P.draw(rng_for(*key, 22), size), n)
    base, grads = scoring(test_u, test_y, panel, n)
    reps = cfg["repeats"]
    cells = {(mode, k): [] for mode in MODES for k in range(len(cfg["alphas"]))}
    rows = np.tile(np.repeat(np.arange(count), 4), reps)
    for j, step in enumerate(np.eye(u.shape[1])*np.pi/2):
        pf, pl = bell(circuits(u+step, n), y, n)
        mf, ml = bell(circuits(u-step, n), y, n)
        cone = affected(n, j)
        factor = len(cone)/n
        restricted = (pl[..., cone].mean(2), ml[..., cone].mean(2))
        err = max(err, abs((restricted[0]-restricted[1])*factor-(pl-ml).mean(2)).max(),
                  abs(np.delete(pl-ml, cone, axis=2)).max(initial=0.))
        probs = (np.stack((f, pf, mf), -1),
                 np.stack((local.mean(2), pl.mean(2), ml.mean(2)), -1),
                 np.stack((local.mean(2), *restricted), -1))
        for k, alpha in enumerate(cfg["alphas"]):
            for r, (mode, table) in enumerate(zip(MODES, probs)):
                mul = 1 if mode == "global" else n
                scale = factor if mode == "cone" else 1.
                both = []
                for s, p in enumerate(np.split(table, 2, axis=1)):
                    h, g, mean, var, cost = moments(p, scale, alpha)
                    shots, bill = measured(p, scale, alpha, rows, (*key, 100, j, k, r, s),
                                           cfg, budget)
                    obs = shots.reshape(reps, count, 4).mean(2)
                    both.append((h, g, mean, var, cost, obs, bill))
                (hp, gp, vp, av, ac, sp, bp), (hq, gq, vq, bv, bc, sq, bq) = both
                proj = mul*X/count
                # One output averages 4 shift shots per sign. Average 4 outputs/query.
                cd = proj @ grads[1, j]
                cells[mode, k].append(dict(P=vp@proj, Q=vq@proj, finite=(sp-sq)@proj,
                    common=((gp-gq)/(hp*hq)**(alpha/2))@proj, cost=4*(ac+bc).sum(),
                    varD=(av+bv) @ (cd**2)/4, P_bill=bp, Q_bill=bq))
    result = []
    for (mode, k), cells_j in cells.items():
        mat = lambda name: np.stack([z[name] for z in cells_j])
        a, b = mat("P"), mat("Q")
        net = a-b
        if mode == "cone":
            for s in ("P", "Q"):
                err = max(err, abs(mat(s)-np.stack([v[s] for v in cells["uniform", k]])).max())
        dots = np.einsum("gj,cgj->c", net, grads)
        projected = np.einsum("grj,cgj->rc", mat("finite"), grads)
        hit = lambda z: np.all(z[..., :2] > cfg["eps"], axis=-1)
        cost, var_d = float(mat("cost").sum()), float(mat("varD").sum())
        result.append(dict(mode=mode, alpha=cfg["alphas"][k], P_norm=norm(a), Q_norm=norm(b),
            net_norm=norm(net), common_cos=cosine(net, mat("common")),
            C_cos=cosine(net, grads[0]), negD_cos=cosine(net, grads[1]),
            projection=dots.tolist(), predicted_good=bool(hit(dots)),
            finite_good=int(hit(projected).sum()), finite_C=int((projected[:, 0] > cfg["eps"]).sum()),
            finite_negD=int((projected[:, 1] > cfg["eps"]).sum()),
            conditional_var_D=var_d, finite_var_D=float(projected[:, 1].var(ddof=1)),
            SNR_D_100k=float(dots[1]*(100000/(cost*var_d))**.5),
            expected_cost=cost, finite_mean=projected.mean(0).tolist(),
            P_bill=merge([z["P_bill"] for z in cells_j]),
            Q_bill=merge([z["Q_bill"] for z in cells_j])))
    # Directional check of the global metrics, outside the empirical source.
    step = rng_for(*key, 23).normal(size=Q.weights.shape)
    step /= norm(step)
    eps = 1e-5
    hi, lo = (scoring(test_u+sign*eps*(panel@step), test_y, panel, n, True) for sign in (1, -1))
    fd = float(abs((hi-lo)/(2*eps)-np.einsum("cgj,jg->c", grads, step)).max())
    return dict(teacher=index, starting_C_D_R=(base*[1,-1,-1]).tolist(),
                cone_error=float(err), derivative_error=fd, arms=result)


def evaluate(cfg, n):
    budget = {"left": cfg["max_reads"]}
    if n == 0:
        data = controls(cfg, budget)
        bills = [(1 if r["mode"] == "global" and not r["case"].startswith("corr") else 4,
                  r["P"]["bill"], r["Q"]["bill"]) for r in data]
        tech = all(r["passed"] for r in data)
        recommend = tech
        detail = dict(controls=data)
    else:
        data = [one_teacher(cfg, n, j, budget) for j in range(cfg["teachers"])]
        bills = [(n, r["P_bill"], r["Q_bill"]) for x in data for r in x["arms"]]
        tech = all(t["cone_error"] <= 1e-10 and t["derivative_error"] <= 1e-6 for t in data)
        arms = []
        for group in zip(*(t["arms"] for t in data)):
            arms.append(dict(mode=group[0]["mode"], alpha=group[0]["alpha"],
                expected_good=sum(r["predicted_good"] for r in group),
                median_finite=float(np.median([r["finite_good"] for r in group])/cfg["repeats"]),
                **{key: float(np.median([r[key] for r in group])) for key in
                   ("C_cos", "negD_cos", "common_cos", "expected_cost", "SNR_D_100k",
                    "P_norm", "Q_norm", "net_norm", "conditional_var_D")}))
        primary = next(a for a in arms if a["mode"] == "cone" and a["alpha"] == .5)
        recommend = primary["expected_good"] >= 6 and primary["median_finite"] > .5
        detail = dict(teachers=data, arms=arms, primary=primary)
    p, q = (merge([r[k] for r in bills]) for k in (1, 2))
    reads = p["reads"]+q["reads"]
    if reads != cfg["max_reads"]-budget["left"]:
        raise ArithmeticError("Total read imbalance")
    # Controls use only single-qubit rotations. Two layers use 4(n-1) CX each way.
    charges = dict(teacher=p, student=q, inverse=reads,
                   bell_cx=sum(2*w*(a["reads"]+b["reads"]) for w, a, b in bills),
                   source_and_inverse_cx=8*max(0, n-1)*reads)
    return dict(metrics=dict(tech_ok=int(tech), recommend=int(recommend), reads=reads,
                peak=max(p["peak"], q["peak"]), training_reads=0), resources=charges, **detail)


if __name__ == "__main__":
    job = json.load(sys.stdin)
    with threadpool_limits(limits=job["settings"]["threads"], user_api="blas"):
        print(json.dumps(evaluate(job["settings"], job["cell"]["n"]), allow_nan=False))
