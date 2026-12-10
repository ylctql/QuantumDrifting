"""Pre-run budget predictions and seed-paired confirmation summaries."""
import json

import numpy as np
import pandas as pd
from mechanism_analysis import interval
from conditional_trial import test_conditions
from trajectory_mechanism import predictions_input
from unravel_source import codes


KEYS=["n","family","seed","instance","angle","time"]


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def coefficients(archive):
    gaps=pd.read_csv(archive/"contrasts.csv").query(
        "mode=='fixed' and metric=='entropy' and angle in [0,0.5,1]")
    f=[]
    for path in sorted((archive/"confirm").glob("*/inputs-*.json")):
        n,fam,s=path.parent.name.split("-")
        obj=load(path)
        f.extend(dict(r,n=int(n[:-1]),family=fam,seed=int(s),budget=obj["budget"]) for r in obj["rows"])
    frame=gaps.merge(pd.DataFrame(f)[KEYS+["budget","single"]],on=KEYS+["budget"],validate="one_to_one")
    p=frame.pivot(index=KEYS,columns="budget",values=["ar_minus_mmd","single"])
    # Gap is MMD error minus AR error, so a positive change favours AR more.
    dy=p["ar_minus_mmd"][256]-p["ar_minus_mmd"][1024]
    ds=p["single"][1024]-p["single"][256]
    angles=p.index.get_level_values("angle")
    output={}
    for angle in (0.,.5,1.):
        use=angles==angle
        x,y=ds[use].to_numpy(),dy[use].to_numpy()
        slope=float(np.cov(x,y,ddof=0)[0,1]/(x.var()+1e-4))
        output[str(angle)]=dict(mean=float(y.mean()),single_mean=float(x.mean()),slope=slope,rows=len(y))
    return output


def forecasts(n,cs,eval_cs,raw,lock):
    covariates={}
    for budget in (256,1024):
        stats=[]
        for h,_,_ in raw:
            counts=np.unique(codes(h[:budget]),return_counts=True)[1]
            stats.append(dict(features=[float((counts==1).sum()/budget),0.]))
        covariates[budget]=[predictions_input(n,c,cs,stats)[4] for c in eval_cs]
    output=[]
    for i,c in enumerate(eval_cs):
        ds=covariates[1024][i]-covariates[256][i]
        rule=lock[str(c.angle)]
        output.append(dict(instance=c.instance,time=c.time,angle=c.angle,delta_single=ds,
                           angle_only=rule["mean"],with_records=rule["mean"]+rule["slope"]*(ds-rule["single_mean"])))
    return output


def check_ensemble_pairs(data,jobs,pilot,stops):
    columns=KEYS+["u","v"]
    expected=pd.MultiIndex.from_tuples([
        (n,f,s,c.instance,c.angle,c.time,c.u,c.v)
        for n,f,s in jobs for c in test_conditions(s,pilot) if c.angle==.5
    ],names=columns).sort_values()
    middle=data[(data.angle==.5)&(data.budget==1024)]
    for step,arms in ((stops[1],("ar","mmd")),(stops[-1],("ar","row_match","mmd","mmd_match"))):
        reference=None
        for arm in arms:
            rows=middle[(middle.step==step)&(middle.arm==arm)].set_index(columns).sort_index()
            if not rows.index.equals(expected) or not np.isfinite(rows[["free_w1","floor"]]).all().all():
                raise ValueError(f"Incomplete ensemble comparison: {arm} at step {step}")
            floor=rows["floor"].to_numpy()
            if reference is not None and not np.array_equal(floor,reference):
                raise ValueError(f"Unequal reference samples: {arm} at step {step}")
            reference=floor


def summarize(root,jobs,pilot,stops):
    all_rows=[]; trace=[]; weights=[]; pred=[]
    for n,f,s in jobs:
        group=dict(n=n,family=f,seed=s)
        folder=root/f"{n}q-{f}-{s}"
        pred.extend(dict(r,**group) for r in load(folder/"forecast.json"))
        for path in folder.glob("fit-*.json"):
            fit=load(path)
            for step,ck in fit["curves"].items():
                info=dict(**group,arm=fit["arm"],budget=fit["budget"],step=int(step))
                all_rows.extend(dict(r,**info) for r in ck["rows"])
                trace.append(dict(**info,train_seconds=ck["seconds"],mean_step_norm=ck["mean_norm"],
                                  max_match_relative_error=ck["match_error"],peak_mib=fit["peak_mib"]))
                weights.extend(dict(r,**info) for r in ck["probes"])
    data=pd.DataFrame(all_rows)
    check_ensemble_pairs(data,jobs,pilot,stops)
    data.to_csv(root/"scores.csv",index=False)
    traces=pd.DataFrame(trace)
    traces.to_csv(root/"cost.csv",index=False)
    pd.DataFrame(weights).groupby(["n","family","seed","budget","arm","step","angle","rule"],
        as_index=False).mean(numeric_only=True).to_csv(root/"early_weights.csv",index=False)
    records=[]; by_seed=[]
    def record(label,values,**info):
        vals=values.groupby(level="seed").mean()
        assert len(vals)==len(set(s for _,_,s in jobs))
        lo,hi=interval(vals.to_numpy())
        records.append(dict(test=label,**info,mean=vals.mean(),lo95=lo,hi95=hi,seeds=len(vals)))
        by_seed.extend(dict(test=label,**info,seed=s,value=v) for s,v in vals.items())
    for (angle,b,step),part in data.groupby(["angle","budget","step"]):
        base=dict(angle=angle,budget=b,step=step)
        record("reference/floor",part[part.arm=="ar"].set_index(KEYS)["floor"],**base)
        for metric in ("free_w1","real_history_w1","nll","gain","mixture_gain","free_energy","paired_fidelity"):
            pivot=part.pivot(index=KEYS,columns="arm",values=metric)
            for arm in pivot:
                record(arm+"/"+metric,pivot[arm],**base)
            for a in ("mmd","born","row","row_match","mmd_match"):
                if a in pivot:
                    record(a+" minus ar/"+metric,pivot[a]-pivot.ar,**base)
    mid=data.query("angle==0.5 and budget==1024").groupby(
        ["n","family","seed","arm","step"],as_index=False).free_w1.mean().merge(traces.query("budget==1024"),
        on=["n","family","seed","arm","step"],validate="one_to_one")
    times=[]
    for (n,f,s),g in mid.groupby(["n","family","seed"]):
        ref=g[g.arm=="ar"].set_index("step")
        for arm,h in g.groupby("arm"):
            hits=h[h.free_w1<=.35].sort_values("step")
            for stop in (stops[1],stops[-1]):
                t=ref.loc[stop,"train_seconds"]
                avail=h[h.train_seconds<=t+1e-9].sort_values("step")
                times.append(dict(n=n,family=f,seed=s,arm=arm,reference_step=stop,seconds_budget=t,
                    observed_step=None if avail.empty else int(avail.step.iloc[-1]),
                    error=None if avail.empty else avail.free_w1.iloc[-1],ar_error=ref.loc[stop,"free_w1"],
                    first_seconds_to_035=None if hits.empty else hits.train_seconds.iloc[0],censored=hits.empty))
    pd.DataFrame(times).to_csv(root/"time_matched.csv",index=False)
    wide=data[data.step==stops[1]].pivot(index=KEYS,columns=["arm","budget"],values="free_w1")
    actual=(wide["mmd",1024]-wide["ar",1024])-(wide["mmd",256]-wide["ar",256])
    tests=pd.DataFrame(pred).merge(actual.rename("observed").reset_index(),on=KEYS,validate="one_to_one")
    for model in ("angle_only","with_records"):
        tests[model+"_correct"]=(tests[model]>0)==(tests.observed>0)
        tests[model+"_mae"]=(tests[model]-tests.observed).abs()
    tests.to_csv(root/"budget_transfer.csv",index=False)
    for f,part in [("all",tests),("facilitated",tests[tests.family=="facilitated"])]:
        if part.empty:
            continue
        frame=part.set_index(KEYS)
        for name,col in (("records accuracy",frame.with_records_correct),("angle accuracy",frame.angle_only_correct),
                         ("records minus angle MAE",frame.with_records_mae-frame.angle_only_mae),
                         ("records minus no-change MAE",frame.with_records_mae-frame.observed.abs())):
            record(f+"/"+name,col,angle="all",budget="difference",step=stops[1])
    out=pd.DataFrame(records)
    out.to_csv(root/"paired.csv",index=False)
    pd.DataFrame(by_seed).to_csv(root/"by_seed.csv",index=False)
    write_report(root,out,pilot,stops[1],stops[-1])


def write_report(root,out,pilot,mid,last):
    def result(name,k):
        return out[(out.test==name)&(out.angle==.5)&(out.budget==1024)&(out.step==k)].iloc[0]
    def line(name,k):
        r=result(name,k)
        ci="单个预跑种子" if pilot else f"配对 95% 区间 [{r.lo95:.4f}, {r.hi95:.4f}]"
        return f"{r['mean']:.4f}（{ci}）"
    primary=result("mmd minus ar/free_w1",mid)
    mechanism=result("row_match minus ar/free_w1",last)
    message=["# 有限测量下的系综生成与漂移更新",
             "缩短流程校验，仅作计时与实现核对。" if pilot else "独立种子正式确认。",
             "## 主检验 · 自由生成的纠缠分布",
             f"监测角 π/8、每训练控制 1024 次制备、{mid} 步。半链二阶 Rényi 熵分布 W1 越低越好。"
             f"原版漂移为 {result('ar/free_w1',mid)['mean']:.4f} bit，原始同核 MMD 为 {result('mmd/free_w1',mid)['mean']:.4f} bit，"
             f"两批独立真轨迹之间为 {result('reference/floor',mid)['mean']:.4f} bit。",
             f"MMD 减漂移为 {line('mmd minus ar/free_w1',mid)} bit。"]
    if not pilot:
        if primary.lo95>0:
            message.append("主检验支持原版漂移在该训练预算下改善这项系综统计量。")
        elif primary.hi95<0:
            message.append("主检验的效应方向相反，原始同核 MMD 的误差更低。")
        else:
            message.append("主检验区间包含零，尚不能确认原版漂移占优。")
    message.extend(["## 机制检验 · 归一化消融",
                    f"{last} 步时，逐步匹配参数位移的行归一化漂移减去原版漂移，W1 变化 {line('row_match minus ar/free_w1',last)} bit。"])
    if not pilot:
        if mechanism.lo95>0:
            message.append("消融后误差升高，支持行列双向归一化在此配置下有益。")
        elif mechanism.hi95<0:
            message.append("消融后误差降低，本设置中仅用行归一化的匹配版本更好。")
        else:
            message.append("机制效应的区间包含零，当前数据不足以确认双向归一化有益。")
    message.append("## 训练速度与等效性")
    for arm,label in (("mmd","原始同核 MMD"),("mmd_match","步长匹配的同核 MMD")):
        contrast=arm+" minus ar/free_w1"
        statement=f"{last} 步时，{label}减去漂移的 W1 差为 {line(contrast,last)} bit。"
        if not pilot:
            eq=result(contrast,last)
            statement+=("达到" if eq.lo95>-.03 and eq.hi95<.03 else "未证实达到")+"预设的 ±0.03 bit 等效界限。"
        message.append(statement)
    message.extend(["## 附加诊断 · 单条历史的读出",
                    f"{mid} 步时，打乱历史对应关系使漂移的读出损失变化 {line('ar/gain',mid)} bit/次。"
                    "正值表示真实配对平均更有利于预测读出。该量只用于描述条件预测能力。",
                    "## 预算变化与运行成本"])
    if not pilot:
        transfer=out[out.test.isin(["facilitated/records minus angle MAE","facilitated/records minus no-change MAE"])]
        message.append("新受控旋转线路上的预算效应预测"+("优于" if len(transfer)==2 and (transfer.hi95<0).all() else "未证实优于")+"两条基线。")
    message.append("by_seed.csv 保存逐种子效应，scores.csv 保存逐条件评分，time_matched.csv 列出相同训练时间的可用成绩和未达标设置，budget_transfer.csv 列出事前预测和实际预算效应。")
    path=root/"report.md"
    tmp=path.with_suffix(".tmp")
    tmp.write_text("\n\n".join(message)+"\n",encoding="utf8")
    tmp.replace(path)
