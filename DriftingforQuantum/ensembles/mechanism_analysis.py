"""Validation lock, blind forecasts and seed-paired analyses."""
import json

import numpy as np
import pandas as pd

from benchmark import save
from evaluation import write_csv
from trajectory_mechanism import ARMS


METRICS=("entropy","alt","moments","state_energy","signed_entropy")
ID=["n","family","seed","budget","instance","time","angle"]
FEATS=["angle_feature","angle2","size","duration","single","estimated_entropy","log_budget"]
PRACTICAL=("born","fidelity_rec","mmd_rec","nearest","product")


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def gather(root,stage):
    rows=[]; times=[]; features=[]
    for folder in sorted((root/stage).iterdir()):
        meta=load(folder/"done.json")
        group={k:meta[k] for k in ("n","family","seed")}
        for path in folder.glob("fit-*.json"):
            r=load(path)
            info=dict(group,budget=r["budget"],arm=r["arm"],depth=r["depth"],rate=r["rate"])
            for step,curve in r["curves"].items():
                rows.extend(dict(s,**info,steps=int(step)) for s in curve["rows"])
                times.append(dict(info,steps=int(step),seconds=curve["seconds"],wall=r["wall"],peak_mib=r["peak_mib"]))
        for path in folder.glob("controls-*.json"):
            r=load(path)
            for name,values in r["rows"].items():
                rows.extend(dict(s,**group,budget=r["budget"],arm=name,depth=0,rate=0.,steps=0) for s in values)
        for path in folder.glob("inputs-*.json"):
            r=load(path)
            features.extend(dict(v,**group,budget=r["budget"]) for v in r["rows"])
    return pd.DataFrame(rows),pd.DataFrame(features),pd.DataFrame(times)


def selected(rows,lock,mode):
    keys=[]
    for size,d in lock["choices"].items():
        for budget,arms in d.items():
            for arm,best in arms.items():
                if mode=="fixed" and arm in ARMS:
                    depth,rate,steps=lock["fixed"]
                else:
                    depth,rate,steps=best["depth"],best["rate"],best["steps"]
                keys.append(dict(n=int(size),budget=int(budget),arm=arm,depth=depth,rate=rate,steps=steps))
    return rows.merge(pd.DataFrame(keys),validate="many_to_one")


def ridge(x,y):
    x=np.asarray(x,float)
    mean=x.mean(0); sd=x.std(0)
    sd[sd<1e-8]=1.
    z=(x-mean)/sd
    coef=np.linalg.solve(z.T@z+len(z)*.01*np.eye(z.shape[1]),z.T@(y-y.mean()))
    return dict(mean=mean.tolist(),sd=sd.tolist(),coef=coef.tolist(),bias=float(y.mean()))


def freeze(root,quick):
    rows,features,_=gather(root,"dev")
    mean=rows.groupby(["n","budget","arm","depth","rate","steps"],as_index=False).entropy.mean()
    best=mean.sort_values(["entropy","depth","steps","rate"]).drop_duplicates(["n","budget","arm"])
    lock=dict(choices={},comparator={},predictors={},fixed=[6,.003,8 if quick else 512])
    for (n,b),group in best.groupby(["n","budget"]):
        conf={r.arm:dict(depth=int(r.depth),rate=r.rate,steps=int(r.steps),validation_w1=r.entropy)
              for r in group.itertuples()}
        lock["choices"].setdefault(str(n),{})[str(b)]=conf
        relevant=rows[(rows.n==n)&(rows.budget==b)&(rows.angle==.5)]
        primary={a:relevant.loc[(relevant.arm==a)&(relevant.depth==conf[a]["depth"])
                    &(relevant.rate==conf[a]["rate"])&(relevant.steps==conf[a]["steps"]),"entropy"].mean()
                 for a in PRACTICAL}
        lock["comparator"].setdefault(str(n),{})[str(b)]=min(PRACTICAL,key=primary.get)
    for mode in ("fixed","selected"):
        scores=selected(rows,lock,mode).pivot(index=ID,columns="arm",values="entropy").reset_index()
        frame=scores.merge(features,on=ID,validate="one_to_one")
        target=(frame.ar_rec-frame.born).to_numpy()
        lock["predictors"][mode]={key:ridge(frame[cols],target) for key,cols in
                                  (("angle",FEATS[:2]),("records",FEATS))}
        # The median is the best validation constant for absolute error; its sign is the majority class.
        lock["predictors"][mode]["constant"]=float(np.median(target))
    save(root/"validation_lock.json",lock)
    return lock


def forecast(inputs,lock):
    out=[]
    for row in inputs:
        v=dict(row)
        for mode,models in lock["predictors"].items():
            for name,cols in (("angle",FEATS[:2]),("records",FEATS)):
                m=models[name]
                v[f"{mode}_{name}"]=float(((np.array([row[k] for k in cols])-m["mean"])/m["sd"])@m["coef"]+m["bias"])
            v[f"{mode}_constant"]=models["constant"]
        out.append(v)
    return out


def contrasts(rows,lock):
    output=[]
    for mode in ("fixed","selected"):
        chosen=selected(rows,lock,mode)
        for metric in METRICS:
            frame=chosen.pivot(index=ID,columns="arm",values=metric).reset_index()
            comp=[lock["comparator"][str(n)][str(b)] for n,b in zip(frame.n,frame.budget)]
            reference=np.array([getattr(r,c) for r,c in zip(frame.itertuples(),comp)])
            diff=frame[ID].copy()
            diff["mode"]=mode; diff["metric"]=metric
            diff["ar_minus_born"]=frame.ar_rec-frame.born
            diff["ar_minus_best"]=frame.ar_rec-reference
            diff["ar_minus_zero"]=frame.ar_rec-frame["product"]
            diff["ar_minus_mmd"]=frame.ar_rec-frame.mmd_rec
            diff["ar_minus_nearest"]=frame.ar_rec-frame.nearest
            diff["ar_minus_paired"]=frame.ar_rec-frame.fidelity_rec
            diff["ar_rec_minus_true"]=frame.ar_rec-frame.ar_true
            diff["fidelity_rec_minus_true"]=frame.fidelity_rec-frame.fidelity_true
            diff["interaction"]=diff.ar_rec_minus_true-diff.fidelity_rec_minus_true
            output.append(diff)
    return pd.concat(output,ignore_index=True)


def interval(values):
    if len(values)<2:
        return [None,None]
    avg=np.random.default_rng(490).choice(values,(10000,len(values))).mean(1)
    return list(np.quantile(avg,[.025,.975]))


def archive_tables(root):
    audit=pd.DataFrame([dict(r,**{k:a[k] for k in ("n","family","seed")})
                        for p in sorted((root/"audit").glob("*/done.json"))
                        for a in [load(p)] for r in a["rows"]])
    audit.to_csv(root/"archive_bias.csv",index=False)
    bins=[]
    for (n,f,b,a,group),v in audit.groupby(["n","family","budget","angle","bucket"]):
        bins.append(dict(n=n,family=f,budget=b,angle=a,bucket=group,shots=int(v.shots.sum()),
                         true_entropy=np.average(v.true_entropy,weights=v.shots),
                         rec_entropy=np.average(v.rec_entropy,weights=v.shots),
                         signed_bias=np.average(v.signed_bias,weights=v.shots),
                         fidelity=np.average(v.fidelity,weights=v.shots)))
    write_csv(root/"bias_counts.csv",bins)


def summarize(root,lock,quick):
    rows,_,timings=gather(root,"confirm")
    timings.to_csv(root/"fit_cost.csv",index=False)
    chosen=selected(rows,lock,"selected")
    chosen.to_csv(root/"selected_scores.csv",index=False)
    diffs=contrasts(rows,lock)
    diffs.to_csv(root/"contrasts.csv",index=False)
    means=chosen.groupby(["n","family","time","angle","budget","arm"],as_index=False)[list(METRICS)].mean()
    means.to_csv(root/"cells.csv",index=False)
    tests=[]
    ent=diffs[diffs.metric=="entropy"]
    middle=diffs[(diffs.budget==1024)&(diffs.angle==.5)]
    seed_means=middle.groupby(["mode","metric","seed"],as_index=False)[
        ["ar_minus_best","ar_minus_born","ar_minus_zero","interaction"]].mean()
    seed_means.to_csv(root/"primary_by_seed.csv",index=False)
    secondary=[]
    for (mode,metric),g in seed_means.groupby(["mode","metric"]):
        for col in ("ar_minus_best","interaction"):
            values=g[col].to_numpy()
            lo,hi=interval(values)
            omit=(values.sum()-values)/(len(values)-1) if len(values)>1 else values
            secondary.append(dict(mode=mode,metric=metric,contrast=col,difference=values.mean(),
                                  lo95=lo,hi95=hi,leave_one_min=omit.min(),leave_one_max=omit.max()))
    write_csv(root/"primary_and_secondary.csv",secondary)
    for (mode,budget,angle),part in ent.groupby(["mode","budget","angle"]):
        for family in ("all",*sorted(part.family.unique())):
            g=part if family=="all" else part[part.family==family]
            v=g.groupby("seed").mean(numeric_only=True)
            for col in ["ar_minus_born","ar_minus_best","ar_minus_mmd","ar_minus_zero","ar_minus_nearest","ar_minus_paired","interaction"]:
                lo,hi=interval(v[col].to_numpy())
                tests.append(dict(mode=mode,budget=budget,angle=angle,family=family,comparison=col,
                             difference=v[col].mean(),seeds=len(v),lo95=lo,hi95=hi))
    write_csv(root/"paired_intervals.csv",tests)
    forecasts=pd.concat([pd.DataFrame(load(p)["rows"]).assign(**load(p)["group"])
                         for p in sorted((root/"blind").glob("*/forecast-*.json"))],ignore_index=True)
    pred=ent.merge(forecasts,on=ID,validate="many_to_one")
    for model in ("angle","records","constant"):
        estimate=np.where(pred["mode"]=="fixed",pred["fixed_"+model],pred["selected_"+model])
        pred[model+"_correct"]=(estimate<0)==(pred.ar_minus_born<0)
        pred[model+"_mae"]=abs(estimate-pred.ar_minus_born)
    pred.to_csv(root/"blind_predictions.csv",index=False)
    pred_stats=[]
    for (mode,b,f),v in pred.groupby(["mode","budget","family"]):
        g=v.groupby("seed").mean(numeric_only=True)
        for model in ("records","angle","constant"):
            acc=g[model+"_correct"].to_numpy(); lo,hi=interval(acc)
            pred_stats.append(dict(mode=mode,budget=b,family=f,model=model,
                                  accuracy=acc.mean(),mae=g[model+"_mae"].mean(),lo95=lo,hi95=hi))
        for other in ("angle","constant"):
            delta=(g.records_correct-g[other+"_correct"]).to_numpy()
            lo,hi=interval(delta)
            pred_stats.append(dict(mode=mode,budget=b,family=f,model="records minus "+other,
                 accuracy=delta.mean(),mae=(g.records_mae-g[other+"_mae"]).mean(),lo95=lo,hi95=hi))
    write_csv(root/"prediction_summary.csv",pred_stats)
    primary=next(r for r in tests if r["mode"]=="selected" and r["budget"]==1024 and r["angle"]==.5
                 and r["family"]=="all" and r["comparison"]=="ar_minus_best")
    mechan=next(r for r in tests if r["mode"]=="fixed" and r["budget"]==1024 and r["angle"]==.5
                and r["family"]=="all" and r["comparison"]=="interaction")
    lines=["# 轨迹重建偏差与生成方法","",
           "主条件为每个训练控制 1024 次制备、监测角 π/8。指标是半链 Rényi-2 熵分布的 Wasserstein 距离。"
           "固定配置的交互量等于更换为重建态后漂移的误差增量减去逐标签拟合的误差增量。","",
           f"经验证选择的漂移减去最强可部署对照，平均误差差为 {primary['difference']:+.4f} bit，按种子配对区间为 {primary['lo95'],primary['hi95']}。",
           f"相同架构和优化设置下的交互量为 {mechan['difference']:+.4f} bit，区间为 {mechan['lo95'],mechan['hi95']}。","",
           "archive_bias.csv 含每个训练条件与出现次数分组的存档审计。bias_counts.csv 按实际记录数加权。"
           "retrospective.csv 对齐旧实验的时间、角度、规模、线路族及种子，分别对训练和测试控制参数取平均，仅作回顾性关联。","",
           "cells.csv 列出各尺寸和线路族；selected_scores.csv 同时给出偏离零纠缠基线的误差、另一个切口、Pauli 二阶矩、射影弦距离能量统计量。"
           "paired_intervals.csv 为逐项区间。blind_predictions.csv 可检查每个独立实例及与仅用角度、常量预测的比较。"
           "XY 线路使用其他三族锁定的配置，再从本族训练记录拟合。精确态、验证参考和测试评分都使用模拟器。"]
    if quick:
        lines.insert(2,"此目录是缩短的端到端校验，样本数仅用于检查与计时。\n")
    tmp=root/"report.tmp"; tmp.write_text("\n".join(lines)+"\n",encoding="utf8"); tmp.replace(root/"report.md")


def retrospective(root,archive):
    rows=[]
    for p in (root/"audit").glob("*/done.json"):
        a=load(p)
        for r in a["rows"]:
            if r["bucket"]=="all":
                rows.append(dict(r,**{k:a[k] for k in ("seed","n","family")}))
    keys=["seed","n","family","time","budget","angle"]
    data=pd.DataFrame(rows).groupby(keys,as_index=False)[["signed_bias","singleton_mass","fidelity"]].mean()
    old=pd.read_csv(archive/"per_instance.csv")
    old=old[(old.depth==6)&old.arm.isin(["ar","born"])]
    rank=old.pivot_table(index=keys,columns="arm",values="entropy_w1").reset_index()
    merged=data.merge(rank,on=keys,validate="one_to_one")
    merged["previous_gap"]=merged.ar-merged.born
    merged.to_csv(root/"retrospective.csv",index=False)
    groups=[]
    for (n,f,b),part in merged.groupby(["n","family","budget"]):
        if len(part)>2 and part.signed_bias.nunique()>1 and part.previous_gap.nunique()>1:
            groups.append(dict(n=n,family=f,budget=b,cells=len(part),
                rank_correlation=part.signed_bias.corr(part.previous_gap,method="spearman")))
    write_csv(root/"retrospective_association.csv",groups)
