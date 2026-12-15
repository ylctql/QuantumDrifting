"""Paired assignment in the global scoring kernel. Entire teacher pairs are resampled."""
from itertools import product
import numpy as np
from normalization_analysis import csv_bytes


def summarize(cfg, records):
    count = cfg["teachers"]
    table, bills, groups = [], [], {}
    base, reference = {}, {}
    for key, state in records:
        n, t, s, mode, a = key
        tag = (n,t)
        init = state["points"]["total"][0]["weights"]
        if base.setdefault(tag, init) != init:
            raise ValueError("Unpaired model start")
        oracle = state["gap"], state["probe"][0]
        if reference.setdefault((n,t,s), oracle) != oracle:
            raise ValueError("Inconsistent teacher reference")
        h = dict(n=n, pair=t, orientation=s, mode=mode, alpha=a)
        b = state["executed"]
        flat = {k:v for k,v in b.items() if k not in ("P","Q")}
        for side in ("P","Q"):
            flat.update({side+"_"+k:v for k,v in b[side].items()})
        bills.append(dict(**h, **flat))
        for pt in state["points"]["total"]:
            v = {k:float(np.mean([p[k] for p in pt["panels"]])) for k in ("A","B","C","D","R","wrong")}
            last = pt["cap"] == cfg["total"][-1]
            row = dict(**h, budget=pt["cap"], updates=pt["updates"], tail=pt["tail"],
                       teacher_reads=pt["teacher_charged"], gap=state["gap"], **v,
                       advantage=v["C"]-v["wrong"], target_probe=state["probe"][0] if last else None,
                       model_probe=state["probe"][1] if last else None)
            table.append(row)
            group = groups.setdefault((n,mode,a,pt["cap"]), {})
            if (t,s) in group:
                raise ValueError("Duplicate observation")
            group[t,s] = row
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    boot = {n:rng.integers(count, size=(cfg["bootstrap"],count)) for n in cfg["widths"]}
    rows, pairs, draws, lookup = [], [], {}, {}
    valid = True
    for n, mode, a, cap in product(cfg["widths"], cfg["modes"], cfg["alphas"], cfg["total"]):
        cell = groups[n,mode,a,cap]
        last = cap == cfg["total"][-1]
        if len(cell) != 2*count:
            raise ValueError("Missing partner")
        by_pair = []
        for i in range(count):
            p, q = cell[i,0], cell[i,1]
            assert p["gap"] == q["gap"]
            g = (p["advantage"] + q["advantage"])
            if cap == 0 and g != 0:
                raise ValueError("Unbalanced initial panel")
            r = dict(n=n, mode=mode, alpha=a, budget=cap, pair=i, N=g, L=p["gap"])
            if last:
                r.update(target_delta=p["target_probe"]-q["target_probe"],
                         model_delta=p["model_probe"]-q["model_probe"])
            else:
                r.update(target_delta=None, model_delta=None)
            pairs.append(r)
            by_pair.append(r)
        num, den = (np.array([z[k] for z in by_pair]) for k in ("N","L"))
        bs = boot[n]
        bden = den[bs].mean(axis=1)
        usable = min(float(den.mean()),float(bden.min())) > cfg["floor"]
        valid &= usable
        def mean(k):
            return float(np.mean([x[k] for x in cell.values()]))
        out = dict(n=n, mode=mode, alpha=a, budget=cap, N=float(num.mean()), L=float(den.mean()),
                   correct=int((num>0).sum()), tied=int((num==0).sum()), pairs=count,
                   **{k:mean(k) for k in ("A","B","C","D","R","wrong","updates","teacher_reads")})
        if usable:
            dist = num[bs].mean(axis=1)/bden
            draws[n,mode,a,cap] = dist
            lo, hi = np.quantile(dist,[.025,.975])
            out.update(J=float(num.mean()/den.mean()), low=float(lo), high=float(hi))
        else:
            out.update(J=None, low=None, high=None)
        out.update(probe_alignment=None,probe_agree=None,target_rms=None)
        if last:
            t, m = (np.array([r[k] for r in by_pair]) for k in ("target_delta","model_delta"))
            out.update(probe_alignment=float(t@m/(t@t)) if t@t else None,
                       probe_agree=int((t*m>0).sum()), target_rms=float(np.sqrt(np.mean(t**2))))
        rows.append(out)
        lookup[n,mode,a,cap] = out
    primary = {}
    decision = "unresolved_gap"
    if valid:
        end = cfg["total"][-1]
        estimates, sims, direction = [], [], True
        for n in cfg["widths"]:
            p, b = lookup[n,"local",1,end], lookup[n,"site",1,end]
            start = lookup[n,"local",1,0]
            estimates.append([p["J"], p["J"]-b["J"]])
            j = draws[n,"local",1,end]
            sims.append([j, j-draws[n,"site",1,end]])
            direction &= p["C"]>start["C"] and p["D"]<start["D"]
        estimate = np.mean(estimates, axis=0)
        lo, hi = np.quantile(np.mean(sims,axis=0),[.0125,.9875],axis=1)
        primary = dict(estimands=["J","J_minus_site"], estimates=estimate.tolist(), low=lo.tolist(),
                       high=hi.tolist(), by_width=estimates, improves_C_D=direction)
        decision = "inconclusive"
        if estimate[0] >= cfg["threshold"] and min(lo)>0 and np.min(estimates)>0 and direction:
            decision = "supported"
        elif hi[0]<cfg["threshold"] or hi[1]<=0:
            decision = "unsupported"
    total = {k:sum(r[k] for r in bills) for k in bills[0] if k not in
             ("n","pair","orientation","mode","alpha","P_peak","Q_peak")}
    total.update({s+"_peak":max(r[s+"_peak"] for r in bills) for s in ("P","Q")})
    return (dict(paths=len(records), decision=decision, primary=primary, totals=total, curves=rows),
            {k+".csv":csv_bytes(v) for k,v in [("observations",table),("pairs",pairs),
                                              ("resources",bills),("curves",rows)]})
