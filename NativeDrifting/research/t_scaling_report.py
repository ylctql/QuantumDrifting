"""NATIVE-026. Calibrated T is the only decision variable, R is diagnostic."""
import csv
from io import BytesIO, StringIO

import numpy as np
import scaling_analysis as stats


def outcome(spec,paths,eps):
    caps=spec["budgets"]
    k=len(caps)
    ix=[stats.hit(a["scores"],eps) for a in paths]
    bins=stats.bins(ix,k)
    cumulative=np.cumsum(bins[:-1])
    mid=stats.median_bin(bins/len(paths))
    end=np.array([max(a["scores"][-1])<=eps for a in paths])
    steps=[a["steps"][-1 if j is None else j+1] for j,a in zip(ix,paths)]
    hits=len(paths)-int(bins[-1])
    return dict(median=None if mid is None else caps[mid+1],count=hits,censored=int(bins[-1]),
                cumulative=cumulative.tolist(),intervals=[stats.wilson(int(c),len(paths)) for c in cumulative],
                final_both=int(end.sum()),retained=sum(int(v and j is not None) for v,j in zip(end,ix)),
                restricted_mean=float(bins@np.array(caps[1:]+[caps[-1]])/len(paths)),
                steps_at_hit_or_cap=float(np.mean(steps)))


def summarize(spec,rows,lock):
    eps=spec["epsilon"]
    cutoffs=[eps,*spec["secondary"]]
    cap=spec["budgets"][-1]
    comp=stats.compare(spec,rows,lock)
    training=stats.pooled([r[k]["bill"] for r in rows for k in ("qdm","ot")])
    if training["inverse"]!=2*cap*len(rows):
        raise ValueError("Incomplete training exposure")
    out=dict(training=training,diagnostic=stats.pooled([r["diag"]["sweep"] for r in rows]),
             comparison=comp,score_events=len(rows)*2*spec["panel"]*(4+2*len(spec["budgets"])),
             sizes={})
    for n in spec["fit"]+spec["predict"]:
        block=[r for r in rows if r["n"]==n]
        if len(block)!=spec["teachers"]:
            raise ValueError("Unpaired teachers")
        guards={name:sum(max(r["diag"][name])<=eps for r in block) for name in ("initial","oracle","wrong")}
        if guards["wrong"]>.25*len(block):
            comp["flags"].append(f"wrong-{n}")
            comp["decision"]="inconclusive"
        cell=dict(controls=guards,baseline=spec["units"][str(n)],
                  first_sweep=float(np.mean([r["diag"]["sweep"]["inverse"] for r in block])))
        for key in ("qdm","ot"):
            paths=[r[key] for r in block]
            scores=np.asarray([a["scores"] for a in paths])
            relative=np.asarray([a["relative"] for a in paths])
            gates={str(t):outcome(spec,paths,t) for t in cutoffs}
            for v in gates.values():
                v["mean_sweeps_at_hit_or_cap"]=v["steps_at_hit_or_cap"]/(6*n-2)
            cell[key]=dict(T=scores.mean(axis=(0,2)).tolist(),R=relative.mean(axis=(0,2)).tolist(),
                           mean_updates=np.mean([a["steps"] for a in paths],axis=0).tolist(),
                           thresholds=gates,tail_reads=sum(a["tail"] for a in paths),
                           bill=stats.pooled([a["bill"] for a in paths]))
        diff=np.array([np.mean(r["qdm"]["scores"],axis=1)-np.mean(r["ot"]["scores"],axis=1) for r in block])
        ix=np.random.default_rng([spec["bootstrap_seed"],n]).integers(len(block),size=(spec["bootstrap"],len(block)))
        cell["gap"]=diff.mean(axis=0).tolist()
        cell["gap95"]=np.percentile(diff[ix].mean(axis=1),[2.5,97.5],axis=0).T.tolist()
        out["sizes"][str(n)]=cell
    return out


def text_files(spec,result,lock):
    caps=spec["budgets"]
    eps=spec["epsilon"]
    levels=[eps,*spec["secondary"]]
    comp=result["comparison"]
    label={"inconclusive":"证据不足","power-missed":"温和幂律预测失败",
           "exponential-favored":"本范围内倾向指数","moderate-power":"本范围内支持温和幂律"}
    def med(v):
        return f"{v:,}" if v is not None else f">{caps[-1]:,}"
    def fmt(ci):
        return "不可估计" if ci[0] is None else "[%.3f, %.3f]"%tuple(ci)
    count=spec["teachers"]
    lines=["# NATIVE-026 校准误差 T 与总测量成本","",
           f"**{label[comp['decision']]}**。主门槛 T ≤ {eps:.2f}，两份面板同时通过，连续两档取第二档。"
           f"每尺寸 {count} 对独立训练，所有轨迹均执行到 {caps[-1]:,} 次模拟读数。",
           "", "判定限制为 "+("、".join(comp["flags"]) or "无异常标记")+"。",
           "", "![达标成本和固定预算误差](scaling.png)","",
           "## 首次达标与末档表现","",
           "中位数只取首次达到半数的预算档。保持数为曾连续达标且末档两面板仍合格的条数，分母为曾达标数。",
           "", "|比特|方法|达标数|达标率 95% 区间|末档保持|"+"|".join(f"T≤{x:.2f} 中位读数" for x in levels)+"|末档平均 T|末档平均 R|",
           "|---:|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    text=StringIO()
    csvout=csv.writer(text,lineterminator="\n")
    csvout.writerow(["n","method","cap","mean_T","mean_R","mean_updates","qdm_minus_ot_T","lo95","hi95"]
                    +[f"cumulative_T_le_{v:.2f}" for v in levels])
    for n in spec["fit"]+spec["predict"]:
        cell=result["sizes"][str(n)]
        for rule in ("qdm","ot"):
            arm=cell[rule]
            gates=[arm["thresholds"][str(v)] for v in levels]
            g=gates[0]
            keep=f"{g['retained']}/{g['count']}" if g["count"] else "无"
            lines.append(f"|{n}|{rule.upper()}|{g['count']}/{count}|{fmt(g['intervals'][-1])}|{keep}|"
                         +"|".join(med(q["median"]) for q in gates)+f"|{arm['T'][-1]:.4f}|{arm['R'][-1]:.4f}|")
            for i,b in enumerate(caps):
                csvout.writerow([n,rule,b,arm["T"][i],arm["R"][i],arm["mean_updates"][i],
                                 cell["gap"][i],*cell["gap95"][i],
                                 *[q["cumulative"][i-1] if i else 0 for q in gates]])
    lines+=["","## 预测检查","",
            "拟合仅使用 2 至 8 比特，10 和 12 比特用于预测检验。末档仍未达标的样本贡献右尾概率。"]
    if comp["flags"]:
        lines+=["","未通过判定前提。下面的预测只供排查，不能据此认定增长阶。"]
    else:
        lines+=["",f"拟合幂指数 {comp['alpha']:.3f}，描述区间 {fmt(comp['alpha95'])}。"
                 f"留出平均对数概率差（幂减指数）{comp['gap']:.3f}，条件区间 {fmt(comp['gap95'])}。"]
    for name,m in lock["models"].items():
        forecast=[f"{n} 比特 {med(None if j is None else caps[j+1])}" for n,j in zip(spec["predict"],m["predicted_bins"])]
        lines+=["",f"- {name} 的中位预算预测为 "+ "、".join(forecast)
                + f"。留出平均对数概率为 {comp['scores'][name]['mean_logp']:.3f}。"]
    lines+=["","## 读数账","",
            f"训练共 {result['training']['inverse']:,} 次，另有独立首轮诊断 {result['diagnostic']['inverse']:,} 次。"
            f"按唯一随机输入计，模拟器评分使用 {result['score_events']:,} 个事件。无硬件测量。",
            "", "T 以同尺寸典型错配为单位。0.20 和 0.30 仅作敏感性分析。R 仅作诊断。"
            "两种算法均沿用既有配置，结论限于该两层随机过程族。"]
    return {"summary.md":("\n".join(lines)+"\n").encode(),"curves.csv":text.getvalue().encode()}


def plot(spec,result,lock):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.ticker import PercentFormatter
    fig=Figure(figsize=(11.6,7.4),dpi=145,layout="constrained")
    canvas=FigureCanvasAgg(fig)
    (cost,rate),(curve,gap)=fig.subplots(2,2)
    ns=spec["fit"]+spec["predict"]
    data=[result["sizes"][str(n)] for n in ns]
    caps=spec["budgets"]
    eps=spec["epsilon"]
    for t,col in zip([eps,*spec["secondary"]],["#08776c","#305e9c","#c46628"]):
        gate=[d["qdm"]["thresholds"][str(t)] for d in data]
        cost.plot(ns,[g["median"] or np.nan for g in gate],"-o",color=col,ms=4,label=f"T ≤ {t:.2f}")
        miss=[n for n,g in zip(ns,gate) if g["median"] is None]
        offset={eps:-.12,spec["secondary"][0]:0,spec["secondary"][1]:.12}[t]
        if miss:
            cost.scatter(np.array(miss)+offset,[caps[-1]]*len(miss),color=col,marker="^",s=30)
        rate.plot(ns,[g["count"]/spec["teachers"] for g in gate],"-o",color=col,ms=4)
    cost.set_yscale("log",base=2)
    cost.set_ylim(caps[0]*.85,caps[-1]*1.8)
    cost.axhline(caps[-1],ls=":",color="grey",lw=.8)
    cost.legend(frameon=False,ncols=3,fontsize=8,loc="lower center")
    cost.set_ylabel("Training reads")
    rate.set_ylim(-.03,1.03)
    rate.yaxis.set_major_formatter(PercentFormatter(1))
    rate.axhline(.5,color="grey",lw=.8,ls=":")
    rate.set_ylabel("Fraction of trajectories")
    for n,d in zip(ns,data):
        curve.plot(caps,d["qdm"]["T"],label=str(n),lw=1.75)
    curve.axhline(eps,ls=":",lw=1,color="black")
    curve.set_xscale("log",base=2)
    curve.legend(ncols=3,fontsize=8,frameon=False,title="Qubits")
    curve.set(xlabel="Training reads",ylabel="Mean T")
    for rule,col in [("qdm","#08776c"),("ot","#c46628")]:
        gap.plot(ns,[d[rule]["T"][-1] for d in data],"-o",color=col,label=rule.upper(),ms=4)
    gap.axhline(eps,ls=":",lw=1,color="black")
    gap.legend(frameon=False)
    gap.set_ylabel("Mean T")
    for ax,title in zip((cost,rate,curve,gap),("QDM median budget   /   triangles exceed cap",
                    "QDM confirmed by final budget","QDM error at fixed budgets",f"Terminal error at {caps[-1]:,} reads")):
        ax.set_title(title,loc="left",fontsize=12,fontweight="bold",color="#183449")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.2)
        if ax is not curve:
            ax.set_xticks(ns)
            ax.set_xlabel("Qubits")
            ax.axvspan((spec["fit"][-1]+spec["predict"][0])/2,max(ns)+.25,color="#edf2f8",zorder=-5)
    stream=BytesIO()
    canvas.print_png(stream)
    return stream.getvalue()
