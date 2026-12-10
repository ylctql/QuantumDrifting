"""Score BELL-003 after all predictions are written. Replicates are nested within source."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bell_attribution_core import HIGH, INITS, LEVELS, MASKS, METHODS


def write_csv(df, path):
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp,index=False)
    tmp.replace(path)


def write_report(folder, records, scores):
    rows, variance = [], []
    for r in records:
        seed,init,rep = (r[k] for k in ("seed","init","rep"))
        for m in METHODS:
            value = r["results"][m]
            primary,other = value["primary"],value["outer_check"]
            a,b = primary["var"],other["var"]
            valid = a["ratio"] is not None and b["ratio"] is not None
            variance.append(dict(seed=seed,init=init,rep=rep,method=m,
                ratio=(a["ratio"]+b["ratio"])/2 if valid else np.nan,
                squared_half_difference=((a["ratio"]-b["ratio"])/2)**2 if valid else np.nan,
                noise32=(a["noise32"]+b["noise32"])/2,
                between=(a["between"]+b["between"])/2,negative_between=min(a["between"],b["between"])<0,
                outer_low_diff=other["levels"]["512"]["low"]-primary["levels"]["512"]["low"],
                outer_high_diff=other["levels"]["512"]["high"]-primary["levels"]["512"]["high"],
                outer_action_diff=other["levels"]["512"]["action"]!=primary["levels"]["512"]["action"]))
            metric = scores[seed,init]["metrics"][m]
            delta = metric["delta"]
            fallback = HIGH if init=="structured" else 12
            oracle = HIGH if delta>0 else 12
            default_risk = metric["high" if fallback==HIGH else "low"]
            estimates = [(f"paid-K{k}",primary["levels"][str(k)]) for k in LEVELS]
            estimates += [("outer-K512",other["levels"]["512"])]
            estimates += [(k,value["substitutions"][k]) for k in MASKS if k!="paid"]
            for scenario,e in estimates:
                chosen = e["action"] or fallback
                gain = (int(chosen==HIGH)-int(fallback==HIGH))*delta
                need = fallback!=oracle
                rows.append(dict(seed=seed,init=init,rep=rep,method=m,scenario=scenario,
                    bias=e["point"]-delta,abs_error=abs(e["point"]-delta),width=e["high"]-e["low"],
                    contains=e["low"]<=delta<=e["high"],recommended=int(e["action"]!=0),
                    need=need,right_change=int(need and chosen==oracle),
                    wrong_change=int(not need and chosen!=oracle),risk=default_risk-gain,
                    gain=gain,baseline=default_risk,oracle=default_risk-(int(oracle==HIGH)-int(fallback==HIGH))*delta))
    v = pd.DataFrame(variance)
    df = pd.DataFrame(rows)
    # Each real source has the same two initializations and 24 independent attempts per initialization.
    def aggregate(frame):
        need = frame["need"]
        return dict(n=len(frame),bias=frame.bias.mean(),mae=frame.abs_error.mean(),
            mean_width=frame.width.mean(),interval_coverage=frame.contains.mean(),
            recommendation_rate=frame.recommended.mean(),
            recommend_if_need=frame.loc[need,"recommended"].mean(),
            recommend_if_default_correct=frame.loc[~need,"recommended"].mean(),
            n_need=int(need.sum()),right_changes=frame.right_change.sum(),
            wrong_changes=frame.wrong_change.sum(),mse=frame.risk.mean(),gain=frame.gain.mean(),
            class_mse=frame.baseline.mean(),oracle_mse=frame.oracle.mean())
    def tabulate(keys):
        return pd.DataFrame([dict(zip(keys,key),**aggregate(frame))
                             for key,frame in df.groupby(keys,sort=False)])
    global_scores = tabulate(["method","scenario"])
    write_csv(global_scores,folder/"input-substitutions.csv")
    write_csv(tabulate(["seed","init","method","scenario"]),folder/"cases.csv")
    write_csv(v,folder/"variance-pilots.csv")

    def share(group):
        value = group.ratio.mean()
        undefined = int(group.ratio.isna().sum())
        if undefined:
            value = se = np.nan
        else:
            se = np.sqrt(group.squared_half_difference.sum())/len(group)
        return dict(share=value,lo=value-1.96*se,hi=value+1.96*se,undefined=undefined,
                    negative_between=int(group.negative_between.sum()),
                    outer_action_disagreement=group.outer_action_diff.mean(),
                    outer_low_rms=np.sqrt((group.outer_low_diff**2).mean()),
                    outer_high_rms=np.sqrt((group.outer_high_diff**2).mean()))
    stats = []
    for m,frame in v.groupby("method"):
        stats.append(dict(method=m,group="all",**share(frame)))
        for s,group in frame.groupby("seed"):
            stats.append(dict(method=m,group=str(s),**share(group)))
            if len(group)<len(frame):
                stats.append(dict(method=m,group=f"without-{s}",**share(frame[frame.seed!=s])))
    by_source = pd.DataFrame(stats)
    write_csv(by_source,folder/"variance-by-source.csv")
    seeds = sorted(v.seed.unique())
    fig,ax = plt.subplots(figsize=(8,3.8),layout="constrained")
    for m,shift in zip(METHODS,(-.1,.1)):
        estimates = by_source[by_source.method==m].set_index("group").loc[list(map(str,seeds))]
        visible = np.isfinite(estimates.share.to_numpy())
        if visible.any():
            ax.errorbar((np.arange(len(seeds))+shift)[visible],estimates.share[visible],
                        yerr=(estimates.hi-estimates.share)[visible],fmt="o",label=m,capsize=3)
    ax.axhline(.5,color="0.5",linestyle="--")
    ax.set(xticks=np.arange(len(seeds)),xticklabels=seeds,xlabel="Bell development source",
           ylabel="Inner Monte Carlo variance fraction at K=32")
    if ax.get_legend_handles_labels()[0]:
        ax.legend()
    fig.savefig(folder/"variance-by-source.png",dpi=180)
    plt.close(fig)
    dr = by_source[(by_source.method=="drift")&(by_source.group=="all")].iloc[0]
    verdict = "区间跨越一半或估计未定，归因无定论"
    if dr.lo>.5:
        verdict = "支持原 32 对内层模拟贡献过半方差"
    elif dr.hi<.5:
        verdict = "原 32 对内层模拟的方差贡献低于一半"
    text = ["# BELL-003 开发诊断结果","",f"漂移主判据为 **{verdict}**。固定已付费计数，内层贡献比例为 "
            f"{dr.share:.4f}，近似 95% 计算误差区间 [{dr.lo:.4f}, {dr.hi:.4f}]。",
            f"近零分母的部署数为 {int(dr.undefined)}，至少一个外层重复出现负的校正组间方差的部署数为 {int(dr.negative_between)}。",
            "两套独立外层重复用于估算计算误差，区间未包含跨新源误差或有限外层估计比值的系统偏差。","","| 漂移设置 | 推荐覆盖 | 应改档时推荐 | 正确改档 | 错误改档 | 含弃权收益 MSE |",
            "|---|---:|---:|---:|---:|---:|"]
    for row in global_scores[global_scores.method=="drift"].itertuples():
        text.append(f"| {row.scenario} | {row.recommendation_rate:.1%} | {row.recommend_if_need:.1%} | "
                    f"{row.right_changes} | {row.wrong_changes} | {row.gain:.7f} |")
    text += ["","paid-K 各行只用旧计数。tau、target、model 分别替换目标矩、目标侧概率、模型侧概率，all 同时替换三项。"
             "真值替换只用于定位信息误差。含弃权收益为初值规则 MSE 减当前策略 MSE。","","![八源方差分解](variance-by-source.png)",
             "","[输入替换与两种方法的汇总](input-substitutions.csv) · [逐源逐初值结果](cases.csv) · "
             "[去掉任一源的敏感性](variance-by-source.csv) · [逐部署方差与分位点波动](variance-pilots.csv)"]
    tmp = folder/"report.tmp"
    tmp.write_text("\n".join(text)+"\n",encoding="utf-8")
    tmp.replace(folder/"report.md")
