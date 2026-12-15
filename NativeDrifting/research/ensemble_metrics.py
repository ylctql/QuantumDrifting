"""Independent NATIVE-036 panels and paired development decisions."""
import numpy as np
from ensemble_path import require, matrices, rng_for, teacher_for
from shared_circuits import features
from shared_scoring import fidelity


def within(students, cuda):
    """Student U-statistics in FP64. Remove the diagonal before taking square roots."""
    count, size = students.shape[:2]
    x = students.reshape(count, size, -1)
    if cuda:
        import torch
        x = torch.as_tensor(x, device="cuda")
        f = (x.conj() @ x.transpose(1, 2)).abs()
        f.div_(8).square_().clamp_(0., 1.)
        f.diagonal(dim1=1, dim2=2).zero_()
        dist = (1-f).sqrt_().sum((1, 2)) - size
        z = torch.stack((dist, f.sum((1, 2)), f.square_().sum((1, 2))), dim=1).cpu().numpy()
    else:
        z = []
        for a in x:
            f = np.clip(np.abs((a.conj() @ a.T)/8)**2, 0., 1.)
            np.fill_diagonal(f, 0.)
            z.append((np.sqrt(1-f).sum()-size, f.sum(), np.square(f).sum()))
        z = np.array(z)
    return z/(size*(size-1))


def score(job, points, spec, cuda=False):
    rule = spec["score"]
    n, draws = rule["panels"], rule["student_draws"]
    target = teacher_for(job.base, 1, job.instance).bank
    a = fidelity(target, target)
    np.fill_diagonal(a, 1.)
    norm = np.sqrt(1-a).mean()
    require(norm > 1e-12, "Teacher dispersion too small")
    x = []
    for p in points:
        axis = ("teacher", "total", "end").index(p["axis"])
        for i in range(n):
            rng = rng_for(spec["seeds"]["score"], job.base, job.instance, job.replica, axis, p["cap"], i)
            x.append(features(rng.random((draws, 3)), 4) @ p["weights"])
    b = matrices(np.concatenate(x), 3)
    cross = fidelity(target, b).reshape(4, len(x), draws)
    stats = within(b.reshape(len(x), draws, 8, 8), cuda)
    for index, p in enumerate(points):
        panels = []
        for i in range(index*n, (index+1)*n):
            c = cross[:, i]
            kept = c.max(axis=0) >= rule["min_fidelity"]
            hits = np.bincount(c.argmax(axis=0)[kept], minlength=4)
            d, f, f2 = stats[i]
            panels.append(dict(S=float((2*np.sqrt(1-c).mean()-norm-d)/norm),
                               D1_sq=float(a.mean()+f-2*c.mean()),
                               D2_sq=float((a*a).mean()+f2-2*(c*c).mean()),
                               counts=hits.tolist()))
        p["panels"] = panels
        p.update(aggregate(panels, rule))


def aggregate(panels, rule):
    n = rule["student_draws"] * rule["panels"]
    counts = np.sum([p["counts"] for p in panels], axis=0)
    means = {k: float(np.mean([p[k] for p in panels])) for k in ("S", "D1_sq", "D2_sq")}
    coverage = int(np.count_nonzero(counts >= n * rule["min_mode_mass"]))
    return dict(**means, counts=counts.tolist(), uncovered=int(n-counts.sum()),
                modes=coverage, hit=coverage == 4 and means["S"] <= rule["max_S"])


def first(points, k, predicate):
    consecutive = 0
    for p in points:
        consecutive = consecutive+1 if predicate(p) else 0
        if consecutive == k:
            return p["cap"]
    return None


def outcome(points, spec):
    t = [p for p in points if p["axis"] == "teacher" and p["cap"] > 0]
    b = [p for p in points if p["axis"] == "total"]
    final = next(p for p in points if p["axis"] == "end" or
                 (p["axis"] == "teacher" and p["cap"] == spec["teacher_cap"]))
    rule = spec["score"]
    k = rule["consecutive"]
    cost = first(t, k, lambda p: p["hit"])
    return dict(A=int(cost is not None), L=cost if cost is not None else spec["teacher_cap"],
                C_star=cost, B_star=first(b, k, lambda p: p["hit"]), S_f=final["S"],
                censored_at=final["bill"]["teacher"] if cost is None else None,
                S_only=first(t, k, lambda p: p["S"] <= rule["max_S"]),
                modes_only=first(t, k, lambda p: p["modes"] == 4),
                diagnostic={str(limit): first(t, k, lambda p: p["S"] <= limit and p["modes"] == 4)
                            for limit in rule["diagnostic_S"]})


def select(rows, spec):
    choices, scores = {}, {}
    for m in spec["methods"]:
        metrics = []
        for i in range(len(spec["rate_and_multiplier"])):
            hits = [r["outcome"] for r in rows if r["job"]["method"] == m and r["job"]["choice"] == i]
            require(len(hits) == spec["tune_teachers"]*spec["tune_starts"], "Incomplete tuning")
            metrics.append(dict(L=float(np.mean([x["L"] for x in hits])),
                                A=sum(x["A"] for x in hits), paths=len(hits),
                                S_f=float(np.mean([x["S_f"] for x in hits])),
                                S_only=sum(x["S_only"] is not None for x in hits),
                                modes_only=sum(x["modes_only"] is not None for x in hits)))
        choices[m] = min(range(len(metrics)), key=lambda j: (metrics[j]["L"], -metrics[j]["A"], metrics[j]["S_f"]))
        scores[m] = metrics
    gate = spec["tune_gate"]
    stopped = [m for m in gate["required_methods"]
               if scores[m][choices[m]]["A"] < gate["min_hits_per_selected_method"]]
    return dict(choices=choices, tuning=scores, zero_hits=stopped)


def decision(bounds, rule):
    lo_l, hi_l = bounds["L"]
    lo_a, hi_a = bounds["A"]
    lo_s, hi_s = bounds["S_f"]
    if hi_l < 0 and lo_a > -rule["max_hit_rate_loss"] and hi_s < rule["max_end_S_loss"]:
        return "supported"
    if lo_l >= 0 or hi_a <= -rule["max_hit_rate_loss"] or lo_s >= rule["max_end_S_loss"]:
        return "unsupported"
    return "inconclusive"


def compare(rows, spec):
    rule = spec["primary"]
    fields = ("L", "A", "S_f")
    means, comparisons = {}, {}
    n = spec["eval_teachers"]
    indices = rng_for(spec["seeds"]["bootstrap"]).integers(n, size=(rule["bootstrap"], n))
    for m in spec["methods"]:
        by_teacher = []
        for t in range(n):
            outcomes = [r["outcome"] for r in rows if r["job"]["method"] == m and r["job"]["instance"] == t]
            require(len(outcomes) == spec["eval_starts"], "Incomplete teacher cluster")
            by_teacher.append(np.mean([[x[k] for k in fields] for x in outcomes], axis=0))
        means[m] = np.array(by_teacher)
    for m, mat in means.items():
        if m == rule["method"]:
            continue
        delta = means[rule["method"]]-mat
        ci = np.quantile(delta[indices].mean(axis=1), rule["interval"], axis=0)
        comparisons[m] = dict(difference=dict(zip(fields, delta.mean(axis=0).tolist())),
                              interval=dict(zip(fields, ci.T.tolist())))
    verdict = decision(comparisons[rule["reference"]]["interval"], rule)
    return dict(verdict=verdict, means={m: dict(zip(fields, v.mean(axis=0).tolist())) for m,v in means.items()},
                paired=comparisons)
