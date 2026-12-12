"""Teacher-block uncertainty and wall-time projections for NATIVE-014."""
import numpy as np
from scipy.stats import chi2, norm, t

from shared_circuits import CELLS


def contrasts(jobs, rows):
    cells, weights = [], []
    families = list(dict.fromkeys(f for f, _ in CELLS))
    for cell, (family, _) in enumerate(CELLS):
        members = [j for j in jobs if j.cell == cell]
        n = max(j.instance for j in members)+1
        scores = np.zeros((n, 2, 2, 2))
        counts = np.zeros_like(scores)
        for j in members:
            idx = (j.instance, (4, 8).index(j.k), ("branch","shared").index(j.arch), ("qdm","ot").index(j.rule))
            scores[idx] += rows[j.key].mean()
            counts[idx] += 1
        if np.min(counts) == 0 or np.min(counts) != np.max(counts):
            raise ValueError("Incomplete paired variance block")
        scores /= counts
        d = scores[:, :, 1, :]-scores[:, :, 0, :]
        both = d.mean(axis=1)
        values = np.column_stack([np.tile(both, 6), both, both[:, 0]-both[:, 1], d.reshape(n, 4),
                                  (scores[:, :, :, 0]-scores[:, :, :, 1]).mean(axis=1)])
        f = families.index(family)
        nsize = sum(k == family for k, _ in CELLS)
        w = np.full(21, 1/(6*nsize))
        w[:12] = 0
        w[2*f:2*f+2] = 1/nsize
        weights.append(w)
        cells.append(values)
    return cells, np.array(weights)


def joint_check(cells, weights, sizes, reps):
    rng = np.random.default_rng(140019)
    noise = np.zeros((reps, 21))
    var = np.zeros_like(noise)
    loo_noise = np.zeros((reps, 6, 2))
    for values, w, n in zip(cells, weights, sizes):
        centered = values-values.mean(axis=0)
        multiplicity = rng.multinomial(n, np.full(len(values), 1/len(values)), size=reps)
        mean = multiplicity@centered/n
        variance = np.maximum(0., multiplicity@(centered**2)/n - mean**2)/(n-1)
        noise += w*mean
        var += w*w*variance
    crit = t.ppf(1-.05/42, np.min(np.where(weights>0, np.array(sizes)[:, None], np.inf), axis=0)-1)
    margin = crit*np.sqrt(var)
    family = noise[:, :12].reshape(reps, 6, 2)
    loo_noise[:] = (6*noise[:, None, 12:14]-family)/5
    result = {}
    for label, shifts in (("homogeneous", [-.04]*6), ("heterogeneous", [.04,.04,-.08,-.08,-.08,-.08]),
                          ("null", [0.]*6), ("boundary", [-.02]*6)):
        m = np.mean(shifts)
        shift = np.r_[np.repeat(shifts, 2), m, m, 0., np.full(4, m), 0., 0.]
        high, low = noise+shift+margin, noise+shift-margin
        fam = high[:, :12].reshape(reps, 6, 2)
        stable = ((high[:, 12:14] < -.02) & (high[:, 15:19].reshape(reps, 2, 2)<0).all(axis=1)
                  & ((fam<0).sum(axis=1)>=5) & (fam<.02).all(axis=1)
                  & ((loo_noise+(6*m-np.array(shifts))[None, :, None]/5)<0).all(axis=1))
        result[label] = dict(stable=stable.mean(axis=0).tolist(),
                             any_practical=float(((high < -.02) | (low > .02)).any(axis=1).mean()))
    result["simultaneous_coverage"] = float((np.abs(noise) <= margin).all(axis=1).mean())
    return result


def size_plan(jobs, rows):
    cells, weights = contrasts(jobs, rows)
    sds = np.stack([v.std(axis=0, ddof=1)*np.sqrt((len(v)-1)/chi2.ppf(.1, len(v)-1)) for v in cells])
    sizes, uncapped = [], []
    for sd in np.max(np.where(weights > 0, sds, 0), axis=1):
        n = 64
        while True:
            c = t.ppf(1-.05/42, n-1)
            if max(c*sd/.015, (c+norm.ppf(.9))*sd/.02) <= np.sqrt(n):
                break
            # Jump toward the solution; use the normal limit as a lower bound.
            lower = (max(norm.ppf(1-.05/42)*sd/.015,
                         (norm.ppf(1-.05/42)+norm.ppf(.9))*sd/.02))**2
            n = max(n+16, 16*int(np.ceil(lower/16)))
        sizes.append(min(n, 256))
        uncapped.append(n)
    reps = 10000 if len(cells[0]) >= 32 else 100
    while True:
        c = t.ppf(1-.05/42, np.min(np.where(weights>0, np.array(sizes)[:, None], np.inf), axis=0)-1)
        se = np.sqrt(np.sum((weights*sds)**2/np.array(sizes)[:, None], axis=0))
        mc = joint_check(cells, weights, sizes, reps)
        need = (c*se>.015) | ((c+norm.ppf(.9))*se>.02)
        enough = min(mc["homogeneous"]["stable"]) >= .8 and mc["null"]["any_practical"] <= .05
        increase = [n<256 and (not enough or np.any(mask & need)) for n, mask in zip(sizes, weights>0)]
        if not any(increase):
            break
        sizes = [n+16*int(inc) for n, inc in zip(sizes, increase)]
    return dict(teachers=sizes, unbounded_requests=uncapped, simultaneous_halfwidths=(c*se).tolist(),
                detectable_beyond_margin=((c+norm.ppf(.9))*se).tolist(), joint_bootstrap=mc,
                trials=reps, precision_met=bool(not need.any() and all(n<=256 for n in uncapped)),
                joint_target_met=bool(enough), projected_confirmation_fits=int(16*sum(sizes)))


def estimate(result, spec):
    sample = result["samples"]
    workers = result["workers"]
    # Use high-budget observations for central slopes; retain both short budgets
    # to show sensitivity to initial acceptance rates and fixed per-fit costs.
    projections = {}
    for cap in (2048, 8192):
        subset = [x for x in sample if x["job"]["budgets"][-1] == cap]
        cost = np.array([x["train"]*spec["budgets"][-1]/cap
                         + len(spec["budgets"])*(x["score"]+x["io"]) for x in subset])
        projections[str(cap)] = dict(development_hours=float(cost.mean()*7680/workers/3600),
                                     variance_hours_if_uniform_config=float(cost.mean()*5120/workers/3600),
                                     confirmation_hours_by_N={str(n):float(cost.mean()*160*n/workers/3600)
                                                              for n in (64, 176, 256)})
    locked_range = []
    for cell in range(len(CELLS)):
        for arch in spec["architectures"]:
            for rule in spec["rules"]:
                costs = [x["train"]*spec["budgets"][-1]/8192 + 4*(x["score"]+x["io"])
                         for x in sample if x["job"]["cell"] == cell and x["job"]["arch"] == arch
                         and x["job"]["rule"] == rule and x["job"]["budgets"][-1] == 8192]
                locked_range.append((min(costs), max(costs)))
    lo, hi = np.mean(locked_range, axis=0)
    reference_scores = [s["score"]+s["io"] for s in sample if s["job"]["instance"] == 1]
    scores = {"256":float(np.mean(reference_scores))}
    scoring_cost = {}
    for key, phase in result["scoring"].items():
        scores[key] = float(np.mean([s["score"]+s["io"] for s in phase["samples"]]))
        scoring_cost[key] = dict(
            dev_rescore_all_cells_hours=4*scores[key]*7680/workers/3600,
            variance_extra_if_locked_all_cells_hours=4*max(0., scores[key]-scores["256"])*5120/workers/3600)
    memory = [s["worker_peak_bytes"] for s in sample+result["full"]+
              [s for phase in result["scoring"].values() for s in phase["samples"]] if s["worker_peak_bytes"]]
    return dict(by_timing_cap=projections,
                variance_hours_config_sensitivity=[lo*5120/workers/3600,hi*5120/workers/3600],
                confirm176_hours_config_sensitivity=[lo*28160/workers/3600,hi*28160/workers/3600],
                observed_max_worker_MiB=max(memory)/2**20 if memory else None,
                larger_panel_scenarios=scoring_cost,
                estimated_main_development_receipt_MiB=float(np.mean([s["bytes"] for s in sample])*4*7680/2**20),
                assumptions="same workers, steady utilisation, linear paid-training cost; four 256-event scoring checkpoints; adaptive rescoring and extra diagnostics excluded")
