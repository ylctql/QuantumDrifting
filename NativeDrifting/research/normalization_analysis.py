"""Fixed estimands for NATIVE-031. Replicas and panels stay inside a teacher."""
import csv
import io
import os
from tempfile import NamedTemporaryFile

import numpy as np


def write_file(path, content):
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as f:
        temp = f.name
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def csv_bytes(rows):
    f = io.StringIO(newline="")
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue().encode("utf-8")


def summarize(cfg, data):
    N, reps = cfg["teachers"], cfg["replicas"]
    if len(data) != len(cfg["widths"])*N*reps*len(cfg["modes"])*len(cfg["alphas"]):
        raise ValueError("Incomplete paths")
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    boot = {n: rng.integers(N,size=(cfg["bootstrap"],N)) for n in cfg["widths"]}
    groups, rows, resources, initial = {}, [], [], {}
    for (n, t, r, mode, a), state in data:
        header = dict(n=n, teacher=t, replica=r, mode=mode, alpha=a)
        b = state["executed"]
        res = {k:v for k,v in b.items() if k not in ("P","Q")}
        for side in ("P","Q"):
            res.update({side+"_"+k:v for k,v in b[side].items()})
        resources.append(dict(**header,**{"final_"+k:v for k,v in res.items()}))
        start = state["points"]["total"][0]
        if initial.setdefault((n,t,r),start) != start:
            raise ValueError("Unpaired initialization")
        for kind, path in state["points"].items():
            for p in path:
                v = {k:float(np.mean([s[k] for s in p["panels"]])) for k in "ABCDR"}
                reads = p["paid"]["inverse"]+p["tail"]
                metrics = dict(**v, updates=p["updates"], total=reads, teacher_reads=p["teacher_charged"],
                               student_reads=reads-p["teacher_charged"], tail=p["tail"])
                rows.append(dict(**header, axis=kind, budget=p["cap"], **metrics))
                d = groups.setdefault((n,mode,a,kind,p["cap"]),{})
                if (t,r) in d:
                    raise ValueError("Duplicate path")
                d[t,r] = metrics
    curves, grid = [], {}
    for n in cfg["widths"]:
        for mode in cfg["modes"]:
            for a in cfg["alphas"]:
                for axis in ("total","steps","teacher"):
                    for cap in cfg[axis]:
                        key = n,mode,a,axis,cap
                        d = groups.get(key,{})
                        # No means over selectively surviving trajectories.
                        if len(d) != N*reps:
                            if axis == "total":
                                raise ValueError("Incomplete primary curve")
                            continue
                        means = {}
                        for metric in d[0,0]:
                            values = np.array([[d[t,r][metric] for r in range(reps)] for t in range(N)]).mean(1)
                            grid[key+(metric,)] = values
                            means[metric] = float(values.mean())
                        lo, hi = np.quantile(grid[key+("R",)][boot[n]].mean(1),[.025,.975])
                        curves.append(dict(n=n,mode=mode,alpha=a,axis=axis,budget=cap,
                                           **means,R_lo=float(lo),R_hi=float(hi)))
    caps = cfg["total"][1:]
    x = np.log2(caps)
    auc, eligible, comparisons = {}, [], []
    for n in cfg["widths"]:
        for mode in cfg["modes"]:
            for a in cfg["alphas"]:
                z = np.stack([grid[n,mode,a,"total",cap,"R"] for cap in caps],axis=1)
                auc[n,mode,a] = np.trapezoid(z,x,axis=1)/(x[-1]-x[0])
        for metric, direction in (("C",1),("D",-1)):
            v = grid[n,"local",.5,"total",caps[-1],metric]-grid[n,"local",.5,"total",0,metric]
            eligible.append(direction*float(v.mean())>0)
    for mode in cfg["modes"]:
        for a in (0,1):
            diff = {n:auc[n,mode,.5]-auc[n,mode,a] for n in cfg["widths"]}
            joint = np.mean([diff[n][boot[n]].mean(1) for n in cfg["widths"]],axis=0)
            lo,hi = np.quantile(joint,[.0125,.9875])
            deltas = {str(n):float(v.mean()) for n,v in diff.items()}
            comparisons.append(dict(mode=mode,reference=a,differences=deltas,
                delta=float(np.mean(list(deltas.values()))),lo=float(lo),hi=float(hi)))
            if mode=="local":
                eligible.append(hi<0 and max(deltas.values())<0)
    local = [c for c in comparisons if c["mode"]=="local"]
    decision = ("advance" if all(eligible) else "endpoint_favored" if any(c["lo"]>0 for c in local)
                else "inconclusive")
    summary = dict(decision=decision,paths=len(data),total_reads=sum(r["final_inverse"] for r in resources),
        comparisons=comparisons,
        areas=[dict(n=n,mode=m,alpha=a,area=float(v.mean())) for (n,m,a),v in auc.items()],
        curves=curves, unavailable=sum(bool(s["missing"]) for _,s in data))
    return summary, {"curves.csv":csv_bytes(curves),"observations.csv":csv_bytes(rows),
                     "resources.csv":csv_bytes(resources)}


def plot(report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    rows = [r for r in report["curves"] if r["axis"]=="total"]
    sizes = sorted(set(r["n"] for r in rows))
    fig, axes = plt.subplots(len(sizes)*2,3,figsize=(13,11),sharex=True,layout="constrained")
    names = ("R   /   relative error  (lower)", "D   /   discrepancy  (lower)", "C   /   cross similarity  (higher)")
    for i, n in enumerate(sizes):
        for j,mode in enumerate(("local","global")):
            for col,metric in enumerate("RDC"):
                ax = axes[i*2+j,col]
                ax.set_facecolor("#f6f9fa")
                ax.spines[:].set_visible(False)
                for a,color in zip((0,.5,1),("#445c8a","#087763","#ba5324")):
                    data = [r for r in rows if (r["n"],r["mode"],r["alpha"])==(n,mode,a)]
                    x = [r["budget"] for r in data]
                    ax.plot(x,[r[metric] for r in data],".-",color=color,label=f"α = {a}",lw=1.8)
                    if not col:
                        ax.fill_between(x,[r["R_lo"] for r in data],[r["R_hi"] for r in data],
                                        color=color,alpha=.09)
                ax.set_xscale("symlog",linthresh=32768,base=2)
                ax.set_xticks([0,32768,131072,524288,2097152,4194304])
                ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_: f"{int(x/1024)}k" if x else "0"))
                ax.grid(color="#dce5ea",lw=.6)
                if not i and not j:
                    ax.set_title(names[col],fontsize=11,loc="left")
                if col==0:
                    ax.set_ylabel(f"{n} qubits   /   {mode}",fontweight="bold")
                if i==len(sizes)-1 and j==1:
                    ax.set_xlabel("Total training shots   (k = 1024)")
                ax.tick_params(labelsize=8,length=0,pad=5)
    axes[0,0].legend(fontsize=8,frameon=False)
    fig.suptitle("Generalized QDM     /     Ising A4     •     Independent global scores     •     R bands: 95% by teacher",
                 fontsize=14,color="#113048")
    target = io.BytesIO()
    fig.savefig(target,format="png",dpi=150)
    plt.close(fig)
    return target.getvalue()
