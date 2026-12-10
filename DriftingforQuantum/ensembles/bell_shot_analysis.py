"""Source-paired endpoint analysis for the Bell per-update measurement sweep."""
from collections import Counter
from itertools import product

import numpy as np

from benchmark import save
from evaluation import write_csv


def summarize(folder, rows, seeds, inits, methods, doses, reps, steps, margin):
    endpoint = str(steps)
    ids = [(r["seed"],r["init"],r["method"],r["batch"],r["rep"]) for r in rows]
    expected = set(product(seeds, inits, methods, doses, reps)) | set(product(seeds, inits, methods, (0,), (0,)))
    if len(set(ids)) != len(ids) or set(ids) != expected:
        raise ValueError("Missing or duplicate dose/seed/initialization/repeat")
    indexed = dict(zip(ids, rows))
    for seed, init in product(seeds, inits):
        block = [r for r in rows if (r["seed"],r["init"]) == (seed, init)]
        if (any(r["steps"] != steps for r in block)
                or any(len({r[k] for r in block}) != 1 for k in ("initial_hash","schedule_hash"))):
            raise ValueError("Mismatched circuit, step count or control/gate schedule")
    rng = np.random.default_rng(106314)
    sample = rng.integers(len(seeds), size=(20000,len(seeds)))
    def estimate(v):
        v = np.asarray(v)
        lower, upper = np.quantile(v[sample].mean(1), [.025, .975])
        return dict(mean=float(v.mean()), lo=float(lower), hi=float(upper))
    def endpoints(init, method, batch):
        return np.array([[indexed[s,init,method,batch,r]["snapshots"][endpoint]["rmse"]
                          for r in (reps if batch else (0,))] for s in seeds])

    curves = [dict(seed=r["seed"], init=r["init"], method=r["method"], dose=r["batch"] or "exact",
                   rep=r["rep"], source=r["source"], step=int(t), **v)
              for r in rows for t,v in r["snapshots"].items()]
    write_csv(folder/"curves.csv", curves)
    ledger = [dict(seed=r["seed"], init=r["init"], method=r["method"], dose=r["batch"] or "exact",
                   rep=r["rep"], source=r["source"], **{k:r[k] for k in
                   ("target","model","inverse","pos_kept","neg_kept","pos_empty","neg_empty","seconds","peak_mib")})
              for r in rows]
    write_csv(folder/"resources.csv", ledger)
    centers, details, comparisons = {}, [], []
    def contrast(name, init, method, values):
        result = estimate(values)
        comparisons.append(dict(contrast=name, init=init, method=method, **result))
        return result
    slopes, gap_changes = {}, {}
    x = np.log(np.asarray(doses)/doses[0])/np.log(4.)
    trend_weights = (x-x.mean())/((x-x.mean())**2).sum()
    for init,method in product(inits,methods):
        oracle = endpoints(init,method,0)
        means, gaps = [], []
        for batch in (*doses, 0):
            v = endpoints(init,method,batch)
            err = estimate(v.mean(1))
            gap = estimate(abs(v-oracle).mean(1))
            signed = estimate((v-oracle).mean(1))
            block = [r for r in rows if (r["init"],r["method"],r["batch"]) == (init,method,batch)]
            details.append(dict(init=init, method=method, dose=batch or "exact", **err,
                                abs_gap=gap["mean"], abs_lo=gap["lo"], abs_hi=gap["hi"],
                                signed_gap=signed["mean"], signed_lo=signed["lo"], signed_hi=signed["hi"],
                                target_per_step=np.mean([r["target"]/steps for r in block]),
                                model_per_step=np.mean([r["model"]/steps for r in block])))
            centers[init,method,batch] = err
            if batch:
                means.append(v.mean(1))
                gaps.append(abs(v-oracle).mean(1))
        slopes[init,method] = np.array(means).T @ trend_weights
        gap_changes[init,method] = contrast("oracle_abs_gap_low_minus_high", init, method, gaps[0]-gaps[-1])
        contrast("error_slope_per_4x", init, method, slopes[init,method])
        contrast("error_low_minus_high", init, method, means[0]-means[-1])
        for i in range(1, len(doses)):
            contrast(f"error_{doses[i]}_minus_{doses[i-1]}", init, method, means[i]-means[i-1])

    interactions = {m:contrast("slope_random_minus_structured", "interaction", m,
                               slopes["random",m]-slopes["structured",m]) for m in methods}
    for init in inits:
        for batch in (*doses, 0):
            contrast(f"drift_minus_mmd_{batch or 'exact'}", init, "both",
                     (endpoints(init,"drift",batch)-endpoints(init,"mmd",batch)).mean(1))
    write_csv(folder/"endpoints.csv", details)
    write_csv(folder/"contrasts.csv", comparisons)

    def interval(r):
        return f"{r['mean']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]"
    parts = ["# Bell 源每步增加测量后的结果",
             f"{len(seeds)} 个开发源，两种初值、两种更新规则，每条轨迹 {steps} 步。每个有限档每源各跑 "
             f"{len(reps)} 套测量随机数。下表为留出控制上四项 Pauli 二阶矩的平均 RMSE，越低越好。",
             "|每潜标签每侧候选数|结构化漂移|结构化 MMD|随机漂移|随机 MMD|\n|---|---:|---:|---:|---:|"]
    for b in (*doses,0):
        cells = "|".join(f"{centers[i,m,b]['mean']:.4f}" for i,m in product(("structured","random"),methods))
        parts[-1] += f"\n|{b or '精确更新'}|{cells}|"
    for init, label in (("structured","结构化"),("random","普通随机")):
        v = gap_changes[init,"drift"]
        judgement = ("支持缩小" if v["lo"]>0 else "支持变大" if v["hi"]<0 else "方向仍不确定")
        high = next(d for d in details if (d["init"],d["method"],d["dose"])==(init,"drift",doses[-1]))
        levels = [centers[init,"drift",b]["mean"] for b in doses]
        desc = sum(b<a for a,b in zip(levels,levels[1:]))
        parts.append(f"{label}初值从 {doses[0]} 增至 {doses[-1]} 后，与本源精确漂移的逐次绝对误差差距"
                     f"平均缩小量为 {interval(v)}，数据{judgement}。最高档的平均绝对差距为 "
                     f"{high['abs_gap']:.4f} [{high['abs_lo']:.4f}, {high['abs_hi']:.4f}]，"
                     f"{'达到' if high['abs_hi'] <= margin else '尚未确认达到'}预设的 {margin:.2f} 接近标准。"
                     f"四次增档中留出误差均值下降 {desc} 次。")
    parts.append("普通随机减结构化的误差斜率差（每增加四倍候选数，正值表示结构化改善更多）："
                 f"漂移 {interval(interactions['drift'])}，同核 MMD {interval(interactions['mmd'])}。"
                 "斜率概括五个有限档，不能代替逐档曲线。")
    high_rows = [r for r in comparisons if r["contrast"] == f"drift_minus_mmd_{doses[-1]}"]
    parts.append(f"最高档的漂移减同核 MMD 误差差值为结构化 "
                 f"{interval(next(r for r in high_rows if r['init']=='structured'))}，普通随机 "
                 f"{interval(next(r for r in high_rows if r['init']=='random'))}。")
    parts.append("![留出误差随每步测量档位变化](dose-response.png)")
    new = [r for r in rows if r["source"] == "new"]
    counts = Counter()
    for r in new:
        counts.update({k:r[k] for k in ("target","model","inverse","seconds")})
    parts.append(f"本轮新增 {len(new)} 条轨迹，训练合计 {counts['seconds']/60:.1f} 分钟，"
                 f"目标源启动 {counts['target']:,} 次，模型制备 {counts['model']:,} 次，"
                 f"逆线路调用 {counts['inverse']:,} 次。逆线路与前两类操作配套执行。"
                 "精确更新是模拟器参考。区间按整源配对重抽样，为开发源上的逐项描述性 95% 区间。")
    draw_figure(folder, centers, methods, doses)
    (folder/"report.md").write_text("\n\n".join(parts)+"\n", encoding="utf-8")
    summary = dict(new_fits=len(new), archive_fits=len(rows)-len(new), **dict(counts),
                   peak_mib=max(r["peak_mib"] for r in new), drift_interaction=interactions["drift"])
    save(folder/"summary.json", summary)
    return summary


def draw_figure(folder, centers, methods, doses):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4), sharey=True, layout="constrained")
    colors = {"drift":"#086680", "mmd":"#ab5323"}
    for ax,init in zip(axes, ("structured","random")):
        for m in methods:
            stats = [centers[init,m,b] for b in doses]
            y = [r["mean"] for r in stats]
            ax.errorbar(doses,y,yerr=[[r["mean"]-r["lo"] for r in stats],[r["hi"]-r["mean"] for r in stats]],
                        marker="o" if m=="drift" else "s", capsize=3, color=colors[m])
            ax.axhline(centers[init,m,0]["mean"], color=colors[m], lw=1.2, ls="--")
        ax.set_xscale("log",base=4)
        ax.set_xticks(doses, list(map(str,doses)))
        ax.set_xlabel("Proposals per label per side per update")
        ax.set_title(init.capitalize() + " initialization")
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Held-out moment RMSE")
    handles = [Line2D([],[],color=colors[m],marker=k,label=lab) for m,k,lab in
               (("drift","o","Drift"),("mmd","s","MMD"))]
    handles.append(Line2D([],[],color=".3",ls="--",label="Exact reference"))
    axes[0].legend(handles=handles, fontsize=8)
    fig.savefig(folder/"dose-response.png", dpi=190)
    plt.close(fig)
