"""Lock development choices, then score held-out physical conditions by seed."""
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from mechanism_analysis import interval, load
from mechanism_benchmark import cell_name
from tail_study import direct_features, quantiles, ridge_fit, ridge_predict


RATES=(.001,.003,.009)
PENALTIES=(.02,.2,2.)


def curve_file(folder,source,arm,rate):
    return folder/f"fit-{source}-{arm}-{rate}.npz"


def direct(z,tau):
    return direct_features(z["train"],z["test"],z["train_entropy"],z["repeat_mass"],tau)


def prior_table(labels,y):
    labels=np.asarray(labels)
    return {name:float(np.mean(y[labels==name])) for name in set(labels)}


def prior_predictions(family,times,table,default):
    return np.array([table.get(f"{family}/{int(t)}",table.get(f"all/{int(t)}",default)) for t in times])


def train_prior(families,times,y):
    return {**prior_table([f"all/{int(t)}" for t in times],y),
            **prior_table([f"{f}/{int(t)}" for f,t in zip(families,times,strict=True)],y)}


def freeze(root,jobs):
    rules={}
    for n in sorted({j[0] for j in jobs}):
        cells=[(root/"dev"/cell_name(*j),j[2],j[1]) for j in jobs if j[0]==n]
        refs=[]
        for folder,_,_ in cells:
            with np.load(folder/"meta.npz") as z:
                refs.append(z["reference"])
        tau=float(np.quantile(np.concatenate(refs),.25))
        errs={"ar":{},"mmd":{}}
        feats=[]; full_feats=[]; targets=[]; seeds=[]; times=[]; families=[]; cheap_err={}
        for (folder,seed,family),ref in zip(cells,refs,strict=True):
            q=quantiles(ref)
            target=(ref<tau).mean(1)
            with np.load(folder/"meta.npz") as z:
                cheap,x=direct(z,tau)
                times.extend(z["test"][:,2])
                full_feats.extend(z["full_x"])
            cheap["constant25"]=np.full(len(x),.25)
            families.extend([family]*len(x))
            feats.extend(x); targets.extend(target); seeds.extend([seed]*len(x))
            for name,pred in cheap.items():
                cheap_err.setdefault(name,[]).extend(abs(pred-target))
            for a in errs:
                for lr in RATES:
                    with np.load(curve_file(folder,"rec",a,lr)) as fit:
                        for stop,e in enumerate(fit["entropy"]):
                            pair=(lr,stop)
                            errs[a].setdefault(pair,[]).append(
                                (abs(quantiles(e)-q).mean(),abs((e<tau).mean(1)-target).mean()))
        x=np.array(feats); y=np.array(targets); seeds=np.array(seeds)
        families=np.array(families); times=np.array(times); full_x=np.asarray(full_feats)
        full_errors={p:[] for p in PENALTIES}
        if len(set(seeds))>1:
            for seed in np.unique(seeds):
                keep=seeds!=seed
                pred=ridge_predict(x[~keep],ridge_fit(x[keep],y[keep]))
                cheap_err.setdefault("ridge",[]).extend(abs(y[~keep]-pred))
                for p in PENALTIES:
                    pred=ridge_predict(full_x[~keep],ridge_fit(full_x[keep],y[keep],p))
                    full_errors[p].extend(abs(y[~keep]-pred))
                table=train_prior(families[keep],times[keep],y[keep])
                for f,t,target in zip(families[~keep],times[~keep],y[~keep],strict=True):
                    pred=prior_predictions(f,[t],table,.25)[0]
                    cheap_err.setdefault("prior",[]).append(abs(target-pred))
        p=min(PENALTIES,key=lambda p:(np.mean(full_errors[p]),-p)) if len(set(seeds))>1 else .2
        rule=dict(tau=tau,cheap=min(cheap_err,key=lambda k:np.mean(cheap_err[k])),
                  full=ridge_fit(full_x,y,p),full_penalty=p,
                  full_dev_mae={str(k):float(np.mean(v)) for k,v in full_errors.items() if v},
                  cheap_dev_mae={k:float(np.mean(v)) for k,v in cheap_err.items()},
                  ridge=ridge_fit(x,y),prior=train_prior(families,times,y),main={},opt={},app={},grid={})
        for a,grid in errs.items():
            scores={k:np.mean(v,axis=0) for k,v in grid.items()}
            rule["grid"][a]={f"{k[0]}@{k[1]}":v.tolist() for k,v in scores.items()}
            for key,idx in (("main",0),("opt",0),("app",1)):
                candidates=[k for k in scores if key!="main" or k[1]==1]
                rule[key][a]=list(min(candidates,key=lambda k:(scores[k][idx],k[1],k[0])))
        rules[str(n)]=rule
    return rules


def control_response(df):
    keys=["n","family","seed","time"]
    outputs={"truth":"rate_truth","repeat":"rate_repeat","ar":"app_ar_rate",
             "mmd":"app_mmd_rate","direct":"rate_direct","full":"rate_full"}
    ordered=df.sort_values(keys+["control"])
    for key,group in ordered.groupby(keys):
        if len(group)!=2 or len(group[["u","v"]].drop_duplicates())!=2:
            raise ValueError(f"Expected two distinct control points at {key}")
    indexed=ordered.set_index(keys)
    pairs=pd.DataFrame(index=indexed.index.unique())
    grouped=indexed.groupby(level=keys)
    for arm,col in outputs.items():
        pairs["delta_"+arm]=grouped[col].last()-grouped[col].first()
    for arm in ("repeat","ar","mmd","direct","full"):
        pairs["mae_"+arm]=abs(pairs["delta_"+arm]-pairs.delta_truth)
    pairs["mae_flat"]=abs(pairs.delta_truth)
    for arm in ("flat","mmd","direct","full"):
        pairs["gain_"+arm]=pairs["mae_"+arm]-pairs.mae_ar
    return pairs.reset_index()


def report(root,dev,jobs,rules,pilot):
    rows=[]; costs=[]
    for n,f,s in jobs:
        folder=root/"confirm"/cell_name(n,f,s)
        rule=rules[str(n)]; tau=rule["tau"]
        raw_bill=load(folder/"raw_cost.json"); raw=raw_bill["seconds"]
        with np.load(folder/"meta.npz") as z:
            ref=z["reference"]; repeat=z["repeat"]; test=z["test"]; purity=z["exact_site_purity"]
            bound=z["shot_bound"]; recon=float(z["recon_s"]); prep=float(z["direct_prep_s"])
            ref_s=float(z["ref_s"]); history_s=float(z["history_s"]); mid_recon=float(z["middle_recon_s"])
            shots=int(z["train_shots"]); middle_shots=z["train_entropy"].size
            full_prep=float(z["full_prep_s"])
            x_full=z["full_x"]
            t=perf_counter()
            full=ridge_predict(x_full,rule["full"])
            full_s=perf_counter()-t
            t=perf_counter()
            needs_records=rule["cheap"] not in ("constant25","prior")
            if needs_records:
                cheap,x=direct(z,tau)
                simple=ridge_predict(x,rule["ridge"]) if rule["cheap"]=="ridge" else cheap[rule["cheap"]]
            elif rule["cheap"]=="prior":
                simple=prior_predictions(f,test[:,2],rule["prior"],.25)
            else:
                simple=np.full(len(test),.25)
            simple_s=perf_counter()-t
        q=quantiles(ref); target=(ref<tau).mean(1)
        qr=quantiles(repeat); flags=(repeat<tau).mean(1)
        out=[dict(n=n,family=f,seed=s,control=i,u=c[0],v=c[1],time=int(c[2]),tau=tau,
              q25_truth=q[i,0],q75_truth=q[i,1],rate_truth=target[i],rate_repeat=flags[i],
              rate_direct=simple[i],rate_full=full[i],mae_full=abs(full[i]-target[i]),
              mae_direct=abs(simple[i]-target[i]),floor25=abs(qr[i,0]-q[i,0]),
              floor75=abs(qr[i,1]-q[i,1]),floor_rate=abs(flags[i]-target[i]),
              local_truth=purity[i],shot_lower=bound[i],shot_gap=purity[i]-bound[i]) for i,c in enumerate(test)]
        for kind,source in (("main","rec"),("opt","rec"),("app","rec"),("exact","exact")):
            for a in ("ar","mmd"):
                lr,stop=rule["main" if kind=="exact" else kind][a]
                with np.load(curve_file(folder,source,a,lr)) as z:
                    e=z["entropy"][stop]; p=z["purity"][stop]
                    tm=float(z["seconds"][stop]); steps=int(z["steps"][stop])
                    gen=float(z["generate_s"][stop]); score=float(z["score_s"][stop]); warm=float(z["warm_s"])
                qe=abs(quantiles(e)-q); pred=(e<tau).mean(1)
                for i,row in enumerate(out):
                    for k,val in dict(q25=qe[i,0],q75=qe[i,1],w1=wasserstein_distance(e[i],ref[i]),
                            rate=pred[i],mae=abs(pred[i]-target[i]),local_mae=abs(p[i]-purity[i]),
                            above_bound=p[i]-bound[i]).items():
                        row[f"{kind}_{a}_{k}"]=val
                if kind in ("main","app"):
                    costs.append(dict(n=n,family=f,seed=s,role=kind,method=a,lr=lr,steps=steps,
                        train_shots=shots,raw_s=raw,recon_s=recon,prepare_s=history_s,warm_s=warm,train_s=tm,
                        generate_s=gen,score_s=score,reference_s=ref_s,
                        total_s=raw+recon+history_s+warm+tm+gen+score))
        direct_raw,direct_recon,direct_prep=(raw_bill["middle"],mid_recon,prep) if needs_records else (0.,0.,0.)
        costs.append(dict(n=n,family=f,seed=s,role="app",method="direct",lr=0,steps=0,raw_s=direct_raw,
            train_shots=middle_shots if needs_records else 0,
            recon_s=direct_recon,prepare_s=direct_prep,warm_s=0,train_s=0,generate_s=simple_s,score_s=0,
            reference_s=ref_s,total_s=direct_raw+direct_recon+direct_prep+simple_s))
        costs.append(dict(n=n,family=f,seed=s,role="app",method="full_records",lr=0,steps=0,
            train_shots=shots,raw_s=raw,recon_s=0,prepare_s=full_prep,warm_s=0,train_s=0,
            generate_s=full_s,score_s=0,reference_s=ref_s,total_s=raw+full_prep+full_s))
        for row in out:
            for kind in ("main","opt","exact"):
                d25=row[f"{kind}_mmd_q25"]-row[f"{kind}_ar_q25"]
                d75=row[f"{kind}_mmd_q75"]-row[f"{kind}_ar_q75"]
                row.update({kind+"_gain25":d25,kind+"_gain75":d75,kind+"_interaction":d25-d75})
            row["label_change"]=row["main_interaction"]-row["exact_interaction"]
            row["app_over_direct"]=row["mae_direct"]-row["app_ar_mae"]
            row["app_over_full"]=row["mae_full"]-row["app_ar_mae"]
            row["app_over_mmd"]=row["app_mmd_mae"]-row["app_ar_mae"]
        rows.extend(out)
    df=pd.DataFrame(rows)
    if len(df)!=len(jobs)*(2 if pilot else 6) or df.duplicated(["seed","n","family","control"]).any():
        raise ValueError("Unbalanced confirmatory design")
    df.to_csv(root/"scores.csv",index=False)
    fields=[k for k in df if k not in ("seed","n","family","control","u","v","time")]
    byseed=df.groupby("seed")[fields].mean()
    pairs=control_response(df)
    pairs.to_csv(root/"control_response.csv",index=False)
    response_fields=[f"mae_{a}" for a in ("ar","mmd","direct","full","flat","repeat")]
    response_fields.extend(f"gain_{a}" for a in ("flat","mmd","direct","full"))
    byseed=byseed.join(pairs.groupby("seed")[response_fields].mean().add_prefix("response_"))
    byseed.to_csv(root/"by_seed.csv")
    df.groupby(["n","family"])[fields].mean().to_csv(root/"by_size_family.csv")
    cost=pd.DataFrame(costs)
    cost.to_csv(root/"deployment_cost.csv",index=False)
    def stat(k):
        vals=byseed[k].to_numpy()
        lo,hi=interval(vals)
        return float(vals.mean()),lo,hi
    def fmt(k):
        m,l,h=stat(k)
        return f"{m:.4f}" if l is None else f"{m:.4f} [{l:.4f}, {h:.4f}]"
    def lower(k):
        return stat(k)[1]>0 if len(byseed)>1 else False
    primary=lower("main_gain25") and lower("main_interaction")
    app=all(lower(k) for k in ("app_over_direct","app_over_full","app_over_mmd")) and stat("app_ar_mae")[2]<=.05
    response=all(lower("response_gain_"+a) for a in ("flat","mmd","direct","full"))
    lines=["# 有限测量下的低纠缠轨迹","",
           "工程预跑，仅核对流程和成本。" if pilot else "新种子独立确认。区间为以整颗种子为单位的配对 95% bootstrap 区间。",
           "",f"共 {len(jobs)} 个确认组合、{len(df)} 个测试条件、{len(byseed)} 个独立种子。","",
           "## 分布的低纠缠端能否学得更准","",
           f"漂移和同核 MMD 的 Q25 平均绝对误差分别为 {fmt('main_ar_q25')} 和 {fmt('main_mmd_q25')} bit。",
           f"低端误差改善 {fmt('main_gain25')} bit，高端改善 {fmt('main_gain75')} bit，两者之差为 {fmt('main_interaction')} bit。",
           f"两份独立真值的 Q25、Q75 平均绝对差为 {fmt('floor25')}、{fmt('floor75')} bit。",
           f"全分布 W1 为漂移 {fmt('main_ar_w1')} bit，MMD {fmt('main_mmd_w1')} bit。",
           ("主检验通过。" if primary else "主检验未通过。") if not pilot else "预跑不作假设判定。",
           "", "## 预测低纠缠轨迹的比例","",
           f"平均绝对误差（比例单位）为漂移 {fmt('app_ar_mae')}、MMD {fmt('app_mmd_mae')}、廉价直接估计 {fmt('mae_direct')}、全部记录直接回归 {fmt('mae_full')}。",
           f"漂移相对廉价直接估计、全部记录直接回归、MMD 分别改善 {fmt('app_over_direct')}、{fmt('app_over_full')}、{fmt('app_over_mmd')}。两批真值间的误差为 {fmt('floor_rate')}。",
           ("主检验与应用判据均通过。" if app and primary else
             "应用数值判据通过，主检验未通过；本项只作探索线索。" if app else
             "应用判据未通过。") if not pilot else "预跑不作应用判定。",
           "", "## 改变控制参数后，比例变化能否预测","",
           f"同一线路和深度下共 {len(pairs)} 对留出控制。真实比例变化绝对值平均为 {fmt('response_mae_flat')}，两批真值所得变化的平均绝对差为 {fmt('response_mae_repeat')}。",
           f"对比例变化的平均绝对误差为漂移 {fmt('response_mae_ar')}、MMD {fmt('response_mae_mmd')}、廉价直接估计 {fmt('response_mae_direct')}、全部记录直接回归 {fmt('response_mae_full')}。",
           f"漂移相对预测零变化改善 {fmt('response_gain_flat')}，相对 MMD、廉价直接法、全部记录回归分别改善 {fmt('response_gain_mmd')}、{fmt('response_gain_direct')}、{fmt('response_gain_full')}。",
           "", "## 允许早停和更换训练标签后","",
           f"分别选择早停时机后，低端改善 {fmt('opt_gain25')}，两端改善之差 {fmt('opt_interaction')} bit。",
           f"改用同历史真态，保持各自学习率与实际更新步数，低端改善 {fmt('exact_gain25')}，两端改善之差 {fmt('exact_interaction')} bit。",
           f"重建标签减去精确标签，两端改善之差改变 {fmt('label_change')} bit。这一干预的解释限于所选训练配置。",
           f"中心单比特纯度绝对误差为漂移 {fmt('app_ar_local_mae')}，MMD {fmt('app_mmd_local_mae')}。"
           f"真态平均纯度减去独立测量的粗分组下界估计为 {fmt('shot_gap')}。单比特量只作物理交叉检查。",
           "", "## 对下一步研究的判断","",
           ("缩小版只检验程序。" if pilot else
            "低端与应用判据均通过，成对控制变化也优于预设对照。优先在新角度与预算独立检验这一预测。" if primary and app and response else
            "低端与比例判据通过，对给定控制改变量的相对优势仍待确认。先界定比例预测的适用范围。" if primary and app else
            "低端判据通过。论文目前可主张该预算下的分布拟合改善，比例预测的应用优势尚待确认。" if primary else
            "尚未确认低纠缠端的特定优势。结合配对区间及早停结果判断还能容许多大效果，暂缓把跨角度机制列为主张。"),
           "", "## 资源","",
           "下列为单个确认组合在全部测试控制上部署一次的平均秒数，包含训练记录制备、重建、预处理、拟合和预测评分。独立真值和开发选参单列。",""]
    for a,g in cost[cost.role=='app'].groupby("method"):
        lines.append(f"- {a} 每组平均使用 {g.train_shots.mean():.0f} 条新训练记录，合计 {g.total_s.mean():.2f} 秒，训练 {g.train_s.mean():.2f} 秒，生成或直接预测 {g.generate_s.mean():.3f} 秒。")
    if not pilot:
        lines+=["","## 结果适用于哪些设置","",
                "以下分组按种子等权，只用于界定适用范围。正值越大表示漂移改善越多。","",
                "| 设置 | Q25 改善 (bit) | 低端比高端多改善 (bit) | 比例误差相对全部记录回归改善 (百分点) |",
                "|---|---:|---:|---:|"]
        for name,mask in (("开发所用四类线路",df.family!="facilitated"),("选参留出的受控旋转线路",df.family=="facilitated"),
                          ("深度 6 或 7",df.time!=12),("超过最大训练深度的 12 层",df.time==12)):
            g=df[mask].groupby("seed")[["main_gain25","main_interaction","app_over_full"]].mean().mean()
            lines.append(f"| {name} | {g.main_gain25:.4f} | {g.main_interaction:.4f} | {100*g.app_over_full:.2f} |")
    ledger=[]
    for stage,group in (("dev",dev),("confirm",jobs)):
        for j in group:
            folder=root/stage/cell_name(*j)
            with np.load(folder/"meta.npz") as z:
                entry={k:float(z[k]) for k in ("ref_s","recon_s","history_s","direct_prep_s","full_prep_s")}
            entry.update(stage=stage,n=j[0],family=j[1],seed=j[2],raw_s=load(folder/"raw_cost.json")["seconds"],
                         peak_mib=load(folder/"done.json")["peak_mib"],curves=0,curve_s=0.,
                         exact_prep_s=load(folder/"exact_cost.json")["seconds"] if stage=="confirm" else 0.)
            for p in folder.glob("fit-*.npz"):
                with np.load(p) as fit:
                    entry["curve_s"]+=float(fit["fit_wall_s"])
                entry["curves"]+=1
            ledger.append(entry)
    ledger=pd.DataFrame(ledger)
    ledger.to_csv(root/"resource_ledger.csv",index=False)
    lines+=["","## 实验总账",""]
    for stage,g in ledger.groupby("stage"):
        total=g[["raw_s","recon_s","history_s","direct_prep_s","full_prep_s","ref_s","curve_s","exact_prep_s"]].sum().sum()
        lines.append(f"- {stage} 共 {g.curves.sum()} 条训练曲线，主要计算环节合计 {total/3600:.3f} 个工作进程小时，其中独立评测数据制备 {g.ref_s.sum()/3600:.3f} 小时。")
    lines+=["", "selection.json 保存阈值和开发选择。control_response.csv 保存逐对控制响应。scores.csv、by_seed.csv、by_size_family.csv、deployment_cost.csv、resource_ledger.csv 给出逐条件结果、种子与线路分组、部署和实验总账。"]
    (root/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
