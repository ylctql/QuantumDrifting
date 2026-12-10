"""Two-qubit quasi-static dephasing screen. NumPy / SciPy. CPU, <1 minute normally.

Run: python -B -X utf8 noise_screen.py
Writes JSON to stdout; progress to stderr. Scores are ideal device probabilities.
"""
import json
import sys
import time
from collections import defaultdict

import numpy as np
from scipy.optimize import minimize
from scipy.special import iv
from threadpoolctl import threadpool_limits


DIRECTIONS = [(1, 0), (0, 1), (1, 1), (1, -1)]
weights = defaultdict(float)
for scale in (1, 4):
    for dx, dy in DIRECTIONS:
        for order in range(1, 5):
            weights[scale * order * dx, scale * order * dy] += 2 * np.exp(-1) * iv(order, 1) / 8
FREQ = np.array(list(weights))
W = np.array(list(weights.values()))
C0 = np.exp(-1) * iv(0, 1)
TEST = np.array([(3, 7), (7, 3), (5, -9), (9, -5), (11, 2), (2, 11),
                 (4, -13), (13, -4), (15, 5), (5, 15), (7, -12), (12, -7)])
SHOTS = 96
ATOMS = 16
BOUND = .42
STEPS = (16, 64, 256, 768)
GRID_ITERS = (32, 128, 512, 1536)
FIT_ITERS = (8, 24, 64, 192)
GRID = np.stack(np.meshgrid(np.linspace(-BOUND, BOUND, 25), np.linspace(-BOUND, BOUND, 25)),
                axis=-1).reshape(-1, 2)


def values(points, frequencies):
    a = points @ frequencies.T
    return np.cos(a), np.sin(a)


def data(seed, family):
    rng = np.random.default_rng(seed)
    rotation = rng.uniform(-np.pi, np.pi)
    rot = np.array([[np.cos(rotation), -np.sin(rotation)], [np.sin(rotation), np.cos(rotation)]])
    shift = rng.uniform(-.035, .035, 2)
    if family == "multimode":
        modes = np.array([[-.21, -.09], [.025, .17], [.21, -.09]]) @ rot.T + shift
        probs = np.array([.5, .3125, .1875])
        cov = rot @ np.array([[.027**2, .00016], [.00016, .021**2]]) @ rot.T
    else:
        modes = shift[None, :]
        probs = np.array([1.])
        cov = rot @ np.diag([.11**2, .065**2]) @ rot.T

    def characteristic(freq):
        c, s = values(modes, freq)
        damping = np.exp(-.5 * np.sum((freq @ cov) * freq, axis=1))
        return np.r_[probs @ c * damping, probs @ s * damping]

    true_train = characteristic(FREQ)
    observed = rng.binomial(SHOTS, np.clip((1 + true_train) / 2, 0, 1)) * (2 / SHOTS) - 1
    initial = rng.uniform(-.24, .24, (ATOMS, 2))
    return observed, characteristic(TEST), initial


def predict(points, freq, probs=None):
    c, s = values(points, freq)
    if probs is None:
        return np.r_[c.mean(0), s.mean(0)]
    return np.r_[probs @ c, probs @ s]


def eval_score(prediction, truth):
    return float(.5 * np.sqrt(np.mean((prediction - truth)**2)))


def particles(obs, initial, method):
    ct, st = np.split(obs, 2)
    points = initial.copy()
    snapshots = []
    for step in range(1, max(STEPS) + 1):
        c, s = values(points, FREQ)
        cq, sq = c.mean(0), s.mean(0)
        gp = ((-s * ct + c * st) * W) @ FREQ
        gq = ((-s * cq + c * sq) * W) @ FREQ
        hp = C0 + (c * ct + s * st) @ W
        hq = C0 + (c * cq + s * sq) @ W
        if min(hp.min(), hq.min()) < .04:
            raise ValueError("Kernel mean too small for this development protocol")
        normalised = gp / hp[:, None] - gq / hq[:, None]
        if method == "drift":
            field = normalised
        else:
            field = gp - gq
            # Match each physical angular step to normalized drift at this same state.
            length = np.linalg.norm(normalised, axis=1)
            field *= (length / np.maximum(np.linalg.norm(field, axis=1), 1e-12))[:, None]
        points = np.clip(points + .075 * field, -BOUND, BOUND)
        if step in STEPS:
            snapshots.append(predict(points, TEST))
    return snapshots


def likelihood(obs, init):
    def objective(flat):
        c, s = values(flat.reshape(-1, 2), FREQ)
        mu = np.clip(np.r_[c.mean(0), s.mean(0)], -1+1e-9, 1-1e-9)
        loss = -np.sum(((1+obs)*np.log((1+mu)/2) + (1-obs)*np.log((1-mu)/2)) / 2)
        dc, ds = np.split((mu-obs)/(1-mu**2), 2)
        grad = ((-s * dc + c * ds) @ FREQ) / ATOMS
        return loss, grad.ravel()
    rows = []
    for iters in FIT_ITERS:
        fit = minimize(objective, init.ravel(), jac=True, method="L-BFGS-B",
                       bounds=[(-BOUND, BOUND)] * init.size,
                       options={"maxiter":iters, "ftol":1e-11})
        rows.append(predict(fit.x.reshape(-1, 2), TEST))
    return rows


def grid(obs):
    c, s = values(GRID, FREQ)
    response = np.column_stack((c, s))
    test_c, test_s = values(GRID, TEST)
    readout = np.column_stack((test_c,test_s))
    prob = np.full(len(GRID), 1 / len(GRID))
    rows = []
    for i in range(1, max(GRID_ITERS)+1):
        mu = np.clip(prob @ response, -1+1e-9, 1-1e-9)
        plus, minus = (1+obs)/(1+mu), (1-obs)/(1-mu)
        # EM for a Bernoulli mixture, given independent windows per shot.
        prob *= (np.mean(plus+minus) + response @ (plus-minus)/len(mu))/2
        prob /= prob.sum()
        if i in GRID_ITERS:
            rows.append(prob @ readout)
    return rows


def gaussian(obs):
    # Fit a full two-dimensional covariance, permitting either sign of correlation.
    def model(v, freq):
        mean = np.array(v[:2]); lower = np.array([[v[2], 0], [v[3], v[4]]])
        damp = np.exp(-.5 * np.sum((freq @ lower)**2, axis=1))
        return np.r_[np.cos(freq @ mean)*damp, np.sin(freq @ mean)*damp]
    def loss(v):
        mu = np.clip(model(v, FREQ), -1+1e-9, 1-1e-9)
        return -np.sum((1+obs)*np.log((1+mu)/2)+(1-obs)*np.log((1-mu)/2))
    result = minimize(loss, [0,0,.1,0,.1], method="L-BFGS-B",
                      bounds=[(-BOUND,BOUND)]*2 + [(.001,.4),(-.4,.4),(.001,.4)])
    return [model(result.x, TEST)]


def run():
    timer = time.monotonic()
    cases = [(split, family, seed + j*100) for split, seeds in
             (("tune", range(7410,7414)), ("screen", range(7610,7618)))
             for j, family in enumerate(("multimode","gaussian")) for seed in seeds]
    rows = []
    interactive = sys.stderr.isatty()
    last = -60
    try:
        for i,(split,family,seed) in enumerate(cases):
            elapsed = time.monotonic()-timer
            if interactive or elapsed-last>20:
                eta = f" ETA {elapsed*(len(cases)-i)/i:.0f}s" if i else ""
                print(f"{split}/{family} {i}/{len(cases)} {elapsed:.1f}s{eta}".ljust(80),
                      end="\r" if interactive else "\n",file=sys.stderr,flush=True)
                last = elapsed
            obs, truth, initial = data(seed, family)
            arms = {"drift":particles(obs,initial,"drift"),"matched_mmd":particles(obs,initial,"mmd"),
                    "particle_mle":likelihood(obs,initial), "grid_em":grid(obs), "gaussian":gaussian(obs)}
            rows.append({"split":split,"family":family,"seed":seed,"rmse":{
                k:[eval_score(p,truth) for p in vv] for k,vv in arms.items()}})
    finally:
        print(f"evaluated {len(rows)}/{len(cases)} in {time.monotonic()-timer:.1f}s",
              file=sys.stderr,flush=True)
    tune = [r for r in rows if r["split"]=="tune"]
    best = {k:int(np.mean([r["rmse"][k] for r in tune],axis=0).argmin()) for k in tune[0]["rmse"]}
    summary = {}
    for fam in ("multimode","gaussian"):
        screen = [r for r in rows if r["split"]=="screen" and r["family"]==fam]
        rates = {k:np.array([r["rmse"][k][j] for r in screen]) for k,j in best.items()}
        summary[fam] = {k:{"mean_rmse":float(v.mean()),"drift_lower":int(np.sum(rates["drift"]<v))}
                        for k,v in rates.items()}
    return {"score":"RMSE of 24 held-out Born probabilities", "shots_per_setting":SHOTS,
            "stopping_choices":{"drift":STEPS,"matched_mmd":STEPS,"particle_mle":FIT_ITERS,"grid_em":GRID_ITERS},
            "selected_index":best, "summary":summary,"rows":rows}

if __name__ == "__main__":
    with threadpool_limits(limits=1):
        print(json.dumps(run(), indent=2, allow_nan=False))
