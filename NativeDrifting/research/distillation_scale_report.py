"""Verify the nested development audit and reconstruct per-teacher paired statistics."""
import argparse
import contextlib
import io
import math

import numpy as np
from scipy.stats import nct, t

import run


def interval(values, alpha, family):
    count = len(values)
    mean = float(np.mean(values))
    sd = float(np.std(values, ddof=1))
    half = float(t.isf(alpha/(2*family), count-1)*sd/math.sqrt(count))
    return dict(mean=mean, sd=sd, half=half, low=mean-half, high=mean+half)


def required(sd, margin, alpha, family, power=None):
    """Plug-in precision or per-contrast probability of clearing the practical boundary."""
    def enough(n):
        critical = t.isf(alpha/(2*family), n-1)
        if power is None or sd == 0:
            return critical*sd/math.sqrt(n) <= margin
        return nct.sf(critical, n-1, math.sqrt(n)*margin/sd) >= power
    lo, hi = 1, 2
    while not enough(hi):
        hi *= 2
    while hi-lo > 1:
        mid = (hi+lo)//2
        if enough(mid):
            hi = mid
        else:
            lo = mid
    return hi


def summarize(proto, blocks):
    s = proto["settings"]
    alpha, margin, power = s["family_alpha"], s["margin"], s["power"]
    methods_total = sum(len(b["selected_rates"]) for b in blocks.values())
    contrasts = methods_total-len(blocks)
    out = dict(budgets=s["readout_budgets"], contrasts_per_budget=contrasts,
               plateau_intervals=2*methods_total, conditions={}, actual_fits=0,
               reads=0, prefix_points=0)
    for cell, block in blocks.items():
        traces = block["traces"]
        seeds = sorted(traces)
        rates = block["selected_rates"]
        source = run.read(run.ROOT/s["source_directory"]/("cell-"+cell+".json"))["body"]["observation"]
        c = dict(teachers=seeds, selected_rates=rates, boundary_rates=source["boundary_rates"],
                 resource_checks=source["metrics"], methods={}, comparisons={})
        out["conditions"][cell] = c
        out["prefix_points"] += block["prefix_points"]
        base = {}
        width = 2*(3*int(cell[1])-1)
        for arm in rates:
            fits = [[traces[seed][str(r)][arm] for r in range(s["restarts"])] for seed in seeds]
            for row in fits:
                for fit in row:
                    out["actual_fits"] += 1
                    out["reads"] += fit["executed"]["student_inverse"]
                    if [p["limit"] for p in fit["curve"]] != s["readout_budgets"]:
                        raise ValueError("Unexpected readout checkpoints")
                    for p in fit["curve"]:
                        b = p["paid"]
                        if not b["student_inverse"] == b["teacher_forward"]+b["student_forward"] <= p["limit"]:
                            raise ValueError("Inconsistent readout accounting")
            values = np.array([[[p["process_ot"] for p in f["curve"]] for f in row] for row in fits])
            sweeps = np.array([[[p["updates"]/width for p in f["curve"]] for f in row] for row in fits])
            base[arm] = values
            a = dict(mean_error=values.mean(axis=(0,1)).tolist(), mean_sweeps=sweeps.mean(axis=(0,1)).tolist(),
                     original_mean_error=values[:,0,:].mean(axis=0).tolist(), steps=[])
            c["methods"][arm] = a
            for ix in (2,3):
                gain = values[:,:,ix]-values[:,:,ix+1]
                ci = interval(gain.mean(axis=1), alpha, 2*methods_total)
                ci.update(inside=bool(ci["low"] >= -margin and ci["high"] <= margin),
                          mean_absolute_run_change=float(np.abs(gain).mean()))
                a["steps"].append(ci)
            a["plateau"] = all(step["inside"] for step in a["steps"])
        for ix in (2,4):
            budget = str(s["readout_budgets"][ix])
            paired = {}
            c["comparisons"][budget] = paired
            for arm in rates:
                if arm == "qdm":
                    continue
                d = base["qdm"][:,:,ix]-base[arm][:,:,ix]
                original = interval(d[:,0], alpha, contrasts)
                ci = interval(d.mean(axis=1), alpha, contrasts)
                within = float(d.var(axis=1, ddof=1).mean())
                between = max(0., ci["sd"]**2 - within/s["restarts"])
                sd_r3 = ci["sd"]
                paired[arm] = dict(original=original, seed_mean=ci, within_sd=math.sqrt(within),
                                   between_sd=math.sqrt(between),
                                   teachers_with_sign_flip=int(((d.min(axis=1)<0)&(d.max(axis=1)>0)).sum()),
                                   n_halfwidth_r3=required(sd_r3, margin, alpha, contrasts),
                                   n_power_r3=required(sd_r3, margin, alpha, contrasts, power),
                                   by_teacher=d.tolist())
    out["planning_examples"] = {str(sd):dict(precision=required(sd, margin, alpha, contrasts),
                                            power=required(sd, margin, alpha, contrasts, power))
                                for sd in (.01,.02,.03,.05,.10)}
    return out


def draw(summary, dest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"qdm":"#151b27", "hst":"#008487", "lhst":"#b45b00", "product-erm":"#6352a4",
              "ot-global":"#008487", "ot-local":"#b45b00", "mmd-exp":"#6352a4", "mmd2":"#b34571"}
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.8), layout="constrained")
    for n, row in zip((2,3), axes):
        for k, ax in zip((1,4), row):
            block = summary["conditions"][f"q{n}-k{k}"]
            ax.axvline(2, color="#8b939b", linewidth=1, linestyle="--", zorder=0)
            for arm, a in sorted(block["methods"].items(), key=lambda item: (item[0]!="qdm",item[0])):
                ax.plot(range(5), a["mean_error"], marker="o", markersize=3, color=colors[arm],
                        label=arm.upper(), linewidth=2 if arm=="qdm" else 1.5)
            ax.set_yscale("log")
            ax.set_xticks(range(5), ["B/4", "B/2", "B", "2B", "4B"])
            ax.set_title(f"{n} qubits, {k} "+("branch" if k==1 else "branches"), loc="left")
            ax.grid(axis="y", alpha=.22)
            ax.legend(fontsize=8, ncol=2, frameon=False)
            if k == 1:
                ax.set_ylabel("Mean process matching error")
    fig.supxlabel("Paid readouts per run (B = 65,536)")
    fig.suptitle("Circuit distillation on 4 paired validation teachers per condition, 3 restarts each")
    fig.savefig(dest, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run","verify"))
    parser.add_argument("--figure", action="store_true", help="Refresh the development learning-curve figure")
    args = parser.parse_args()
    card = "NATIVE-010"
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = run.run(argparse.Namespace(card=card, verify=args.action=="verify", replay=False, confirm=False))
    if code:
        raise ValueError("Incomplete scale audit")
    folder = run.ROOT/buffer.getvalue().split()[0]
    proto = run.read(run.ROOT/f"research/protocols/{card}.json")
    blocks = {c["id"]: run.read(folder/("cell-"+c["id"]+".json"))["body"]["observation"] for c in proto["cells"]}
    summary = summarize(proto, blocks)
    dest = folder/"scale-summary.json"
    if args.action == "verify":
        if run.read(dest) != summary:
            raise ValueError("Scale summary differs from verified receipts")
    else:
        run.publish(dest, summary)
    if args.figure:
        draw(summary, run.ROOT/"research/notes/NATIVE-010-learning-curves.png")
    print(dest)


if __name__ == "__main__":
    main()
