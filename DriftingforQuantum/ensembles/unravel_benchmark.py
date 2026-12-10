"""Full crossed, resumable comparison of learning and rerunning monitored chains."""
import argparse
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import hashlib
import json
import math
import os
from pathlib import Path
import time

for var in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[var]="1"

from benchmark import measure_peak,save
from unravel_console import LEGACY_RESULT_KEYS, Progress
from evaluation import write_csv
from filelock import FileLock
import numpy as np
from threadpoolctl import threadpool_limits
import torch
from unravel_fit import fit,measured_bank,nearest,oracle_bank,records,references
from unravel_source import (ANGLES,BUDGETS,DEPTHS,FAMILIES,SIZES,TEST_TIMES,
                            TRAIN_TIMES,conditions,events,gate_cost,sanity)

ROOT=Path(__file__).resolve().parent
FILES=("unravel_source.py","unravel_fit.py","unravel_benchmark.py","data.py","models.py",
       "scale_study.py","benchmark.py","evaluation.py","guarded_ar.py")
KEY=hashlib.sha256(b"".join((ROOT/f).read_bytes() for f in FILES)).hexdigest()[:10]
KEY=LEGACY_RESULT_KEYS.get(KEY,KEY)
SEEDS=tuple(range(26401,26409))
STEPS=512
CHECKS=((4,"ising"),(6,"xxz"),(8,"brick"),(10,"brick"))


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def jobdir(folder,n,family,seed):
    return folder/f"{n}q-{family}-{seed}"


def plans():
    return [(d,"oracle",0) for d in DEPTHS]+[(d,a,b) for b in BUDGETS for d in DEPTHS for a in ("ar","born")]


def output(folder,d,a,b):
    return folder/f"fit-{d}-{a}-{b}.json"


def status(folder,label,step=0,total=1):
    try:
        save(folder/"status.json",dict(label=label,step=step,total=total))
    except PermissionError:
        pass


def group(root,n,family,seed,cal):
    folder=jobdir(root,n,family,seed)
    folder.mkdir(exist_ok=True)
    with threadpool_limits(1):
        torch.set_num_threads(1)
        cs=conditions(seed,"train",cal)
        tests=conditions(seed,"test",cal)
        steps=16 if cal else STEPS
        count=32 if cal else 192
        stop=root/"stop.request"
        def check():
            if stop.exists():
                raise InterruptedError("Run stopped")
        def context_progress(label,done,total):
            check()
            status(folder,label,done,total)
        status(folder,f"joint shots ({len(cs)} settings)")
        check()
        raw,source_elapsed=records(folder,n,family,seed,cs,max(BUDGETS),lambda i,k:context_progress("joint shots",i,k))
        base=folder/"data.json"
        if not base.exists():
            save(base,dict(seconds=source_elapsed,settings=len(cs)))
        status(folder,"independent source reruns")
        refpath=folder/"reference.json"
        if refpath.exists():
            refs=read(refpath)["rows"]
            for r in refs:
                r["ent"]=np.array(r["ent"]); r["mom"]=np.array(r["mom"])
        else:
            start=time.perf_counter()
            refs=references(n,family,seed,tests,count,BUDGETS,lambda i,k:context_progress("source reruns",i,k))
            save(refpath,dict(seconds=time.perf_counter()-start,
                 rows=[dict(r,ent=r["ent"].tolist(),mom=r["mom"].tolist()) for r in refs]))
        for budget in (0,*BUDGETS):
            check()
            todo=[(d,a,b) for d,a,b in plans() if b==budget and not output(folder,d,a,b).exists()]
            if not todo:
                continue
            status(folder,f"preparing targets B={budget}")
            start=time.perf_counter()
            if budget:
                data,bank=measured_bank(n,cs,raw,budget)
            else:
                data,bank=oracle_bank(n,family,seed,cs,64 if cal else 256)
            prep=time.perf_counter()-start
            info=folder/f"prep-{budget}.json"
            if not info.exists():
                add={}
                if budget:
                    add=dict(repeat_by_context=[z["repeat_mass"] for z in data],
                             nearest=nearest(n,cs,tests,data,refs,seed,count))
                save(info,dict(seconds=prep,**add))
            for d,arm,b in todo:
                check()
                label=f"{arm} depth={d} B={b}"
                status(folder,label)
                start=time.perf_counter()
                res=fit(n,d,arm,cs,data,bank,tests,refs,seed,steps,count,stop,
                        lambda done,total:status(folder,label,done,total))
                res.update(n=n,family=family,seed=seed,depth=d,arm=arm,budget=b,steps=steps,
                           wall=time.perf_counter()-start,peak_mib=measure_peak())
                save(output(folder,d,arm,b),res)
        status(folder,"complete")


def interval(d):
    v=np.asarray(d)
    if len(v)<2:
        return None,None
    lo,hi=np.quantile(np.random.default_rng(680).choice(v,(5000,len(v))).mean(1),[.025,.975])
    return float(lo),float(hi)


def summary(folder,jobs,cal):
    scores=[]; direct=[]; elapsed=[]; repeats=[]
    for n,f,s in jobs:
        path=jobdir(folder,n,f,s)
        cs=conditions(s,"train",cal)
        tests=conditions(s,"test",cal)
        refs=read(path/"reference.json")["rows"]
        src=read(path/"data.json")
        train_cx=sum(gate_cost(n,f,c.time,c.angle) for c in cs)
        prep_times={}
        for i,(c,r) in enumerate(zip(tests,refs,strict=True)):
            for b in BUDGETS:
                info=r["direct"][str(b)]
                direct.append(dict(n=n,family=f,seed=s,instance=c.instance,time=c.time,angle=c.angle,
                        budget=b,entropy_sampling_floor=r["entropy_floor"],moment_sampling_floor=r["moment_floor"],
                        source_cx=r["source_cx"],source_seconds=r["source_seconds"],**info))
        for b in BUDGETS:
            prep=read(path/f"prep-{b}.json")
            prep_times[b]=prep["seconds"]
            for c,m in zip(cs,prep["repeat_by_context"],strict=True):
                repeats.append(dict(n=n,family=f,seed=s,time=c.time,history_bits=events(n,c.time),angle=c.angle,instance=c.instance,budget=b,mass=m))
            for c,r,p in zip(tests,refs,prep["nearest"],strict=True):
                scores.append(dict(n=n,family=f,seed=s,depth=0,arm="nearest",budget=b,time=c.time,
                                   angle=c.angle,instance=c.instance,**p))
        for d,a,b in plans():
            result=read(output(path,d,a,b))
            elapsed.append({k:v for k,v in result.items() if k!="rows"})
            for c,r,p in zip(tests,refs,result["rows"],strict=True):
                # Physical-source preparation cost and statevector CPU seconds have different units.
                quality=(p["entropy_w1"]<=max(.10,2*r["entropy_floor"]) and
                         p["moment_rmse"]<=max(.05,2*r["moment_floor"]))
                gates_saved=r["source_cx"]-result["cx"]
                seconds_saved=r["source_seconds"]-p["sample_seconds"]
                setup=result["train_seconds"]+src["seconds"]*b/max(BUDGETS)
                if a=="ar":
                    setup+=prep_times[b]
                rank_bound=min(n//2,sum(j%2==(n//2-1)%2 for j in range(d)))
                scores.append(dict(n=n,family=f,seed=s,depth=d,arm=a,budget=b,time=c.time,
                    angle=c.angle,instance=c.instance,**p,passes=quality,cx=result["cx"],source_cx=r["source_cx"],
                    entropy_ceiling_bit=rank_bound,unavoidable_entropy_w1=np.maximum(0,np.array(r["ent"])-rank_bound).mean(),
                    training_source_preps=b*len(cs) if b else None,
                    cx_break_even=math.ceil(train_cx*b/gates_saved) if b and quality and gates_saved>0 else None,
                    cpu_break_even=math.ceil(setup/seconds_saved) if b and quality and seconds_saved>0 else None))
    write_csv(folder/"per_instance.csv",scores)
    write_csv(folder/"source_and_direct_estimator.csv",direct)
    write_csv(folder/"training.csv",elapsed)
    write_csv(folder/"repeated_histories.csv",repeats)
    levels=defaultdict(list)
    for v in scores:
        levels[v["n"],v["family"],v["time"],v["angle"],v["budget"],v["depth"],v["arm"],v["seed"]].append(v)
    grouped=defaultdict(dict)
    for key,values in levels.items():
        cell={}
        for k in ("entropy_w1","moment_rmse","passes"):
            if k in values[0]:
                cell[k]=float(np.mean([v[k] for v in values]))
        grouped[key[:-1]][key[-1]]=cell
    cells=[]; pairs=[]
    for (n,f,t,a,b,d,m),seeds in sorted(grouped.items()):
        base=dict(n=n,family=f,time=t,angle=a,budget=b,depth=d,arm=m)
        cells.append(dict(base,seeds=len(seeds),**{k:np.mean([v[k] for v in seeds.values()]) for k in next(iter(seeds.values()))}))
        if m!="ar":
            continue
        for ref,rd in (("born",d),("nearest",0)):
            other=grouped[n,f,t,a,b,rd,ref]
            for metric in ("entropy_w1","moment_rmse"):
                delta=[v[metric]-other[s][metric] for s,v in seeds.items()]
                lo,hi=interval(delta)
                pairs.append(dict(base,reference=ref,metric=metric,delta=np.mean(delta),lo95=lo,hi95=hi))
    write_csv(folder/"cells.csv",cells)
    write_csv(folder/"paired.csv",pairs)
    overview=[]
    for arm in ("ar","born","oracle","nearest"):
        for d in (DEPTHS if arm!="nearest" else (0,)):
            for b in ((0,) if arm=="oracle" else BUDGETS):
                rows=[v for v in scores if (v["arm"],v["depth"],v["budget"])==(arm,d,b)]
                vals=[v["entropy_w1"] for v in rows]
                gates=[v["cx_break_even"] for v in rows if v.get("cx_break_even") is not None]
                overview.append(dict(arm=arm,depth=d,shots=b,entropy_mean=np.mean(vals),entropy_p90=np.quantile(vals,.90),
                    moment_rmse=np.mean([v["moment_rmse"] for v in rows]),gate_payback_fraction=len(gates)/len(rows) if arm in ("ar","born") else None,
                    median_preparations_to_payback=float(np.median(gates)) if gates else None))
    write_csv(folder/"overview.csv",overview)
    lines=["# 跨规模监测线路比较","",
           "半链二阶 Rényi 纠缠熵分布的 Wasserstein 距离用 bit 表示，越低越好。"
           "平均和第 90 百分位覆盖全部测试设置；不同规模和模型各自训练。",""]
    if cal:
        lines+=["这是短校验，步数和线路实例数已缩减，数值仅用于检查流程与计时。",""]
    lines+=["|方法|线路层数|每个训练条件的源制备数|平均熵误差|熵误差第90百分位|二阶矩误差|",
            "|---|---:|---:|---:|---:|---:|"]
    for v in overview:
        lines.append(f"|{v['arm']}|{v['depth']}|{v['shots']}|{v['entropy_mean']:.4f}|{v['entropy_p90']:.4f}|{v['moment_rmse']:.4f}|")
    lines+=["","ar 按完整历史从局域 Pauli 单次读出拟合纯态后做原版吸引–排斥；born 直接对逐次测量写 Born 似然。"
            "oracle 单独使用精确条件态监督，表中 0 标识理想数据权限。nearest 复用相近训练条件的重建态。"
            "所有可训练方法生成时只使用训练历史库；训练长度以外的部分从训练转移频率采样。","",
            "cells.csv 按规模、线路族、演化时间、监测角度、预算和深度拆分。paired.csv 给出以独立随机种子为单位的逐项配对区间。"
            "7、12 层时间及角度 0.25 在训练中未出现，所有测试控制参数均留出。监测次数取比特数乘层数除以 6 的最近整数。"
            "training.csv 还列出后半程的误差变化。per_instance.csv 按跨切口 CZ 次数列出从乘积态出发的熵上限及对应的误差下界。","",
            "source_and_direct_estimator.csv 单列原源线路重复采样的误差底和直接二阶矩估计。直接估计另用测试源的新记录，"
            "只估计有重复标签部分，covered 为其质量比例。低覆盖时此估计不能代表整个系综。","",
            "per_instance.csv 仅对达到预定质量且每份生成成本更低的设置报告回本份数。"
            "熵和二阶矩门槛分别为 0.10 bit 与 0.05，或独立参考重复误差的两倍，取较大者。"
            "CX 成本按指定局域门分解、原生中途测量计数。CPU 成本按 32 份一批的模拟吞吐量计，低预算采集耗时按记录数折算。"
            "每个回本估计承担整套训练数据和一次拟合。开发、理想参照及评分开销单独于部署口径。"]
    tmp=folder/"report.tmp"
    tmp.write_text("\n".join(lines)+"\n",encoding="utf8")
    tmp.replace(folder/"report.md")


def run(workers,cal):
    folder=ROOT/"results"/f"unravel-{'cal' if cal else 'full'}-{KEY}"
    folder.mkdir(parents=True,exist_ok=True)
    jobs=([(n,f,26380+i) for i,(n,f) in enumerate(CHECKS)] if cal else
          [(n,f,s) for s in SEEDS for n in SIZES for f in FAMILIES])
    total=len(jobs)*len(plans())
    count=lambda:sum(1 for _ in folder.glob("*q-*/fit-*.json"))
    with FileLock(str(folder/"active.lock"),timeout=0):
        p=Progress(count(),total)
        print(folder,flush=True)
        p.show("checking dephasing channel and Bell reference")
        pool=None
        try:
            (folder/"stop.request").unlink(missing_ok=True)
            sanity()
            save(folder/"protocol.json",dict(sizes=SIZES,families=FAMILIES,train_times=TRAIN_TIMES,test_times=TEST_TIMES,
                 train_angles=ANGLES,test_angles=(0,.25,.5,1),angle_unit="pi/4",seed_cells=jobs,
                 shots=BUDGETS,depths=DEPTHS,steps=16 if cal else STEPS,learning_rate=.003,batch=16,
                 train_parameters=1 if cal else 6,test_parameters=1 if cal else 3,
                 oracle_samples_per_context=64 if cal else 256,scoring_samples=32 if cal else 192,
                 test_access="independent shots only for direct estimator; exact trajectories only for oracle and scoring",
                 primary="half-chain Renyi-2 entropy W1; matched seeds; fixed final checkpoint",
                 monitors="round(n * depth / 6) cumulative events, cycle over sites, no postselection",
                 gate_cost="specified CX decomposition with native readout; excludes offline CPU-only fitting"))
            queue=iter([j for j in jobs if any(not output(jobdir(folder,*j),*m).exists() for m in plans())])
            pool=ProcessPoolExecutor(max_workers=workers)
            active={}
            finished=p.start_done
            while True:
                while len(active)<workers:
                    job=next(queue,None)
                    if job is None: break
                    existing=len(list(jobdir(folder,*job).glob("fit-*.json")))
                    active[pool.submit(group,folder,*job,cal)]=(job,existing)
                if not active: break
                done,_=wait(active,timeout=.7,return_when=FIRST_COMPLETED)
                for future in done:
                    future.result()
                    _,existing=active.pop(future)
                    finished+=len(plans())-existing
                labels=[]; fraction=0.
                active_fits=0
                for (n,f,s),existing in active.values():
                    active_fits+=len(list(jobdir(folder,n,f,s).glob("fit-*.json")))-existing
                    try:
                        st=read(jobdir(folder,n,f,s)/"status.json")
                        labels.append(f"{n}q/{f} {st['label']} {st['step']}/{st['total']}" if st['total']>1 else f"{n}q/{f} {st['label']}")
                        if "depth=" in st["label"]:
                            fraction+=st["step"]/st["total"]
                    except (OSError,ValueError):
                        labels.append(f"{n}q/{f} starting")
                p.done=finished+active_fits
                p.show(" | ".join(labels) or "aggregating",min(fraction,total-p.done))
            summary(folder,jobs,cal)
            p.done=count()
            if p.start_done<total:
                save(folder/"timing.json",dict(seconds=time.perf_counter()-p.start,finished=p.done-p.start_done,
                     already_done=p.start_done,workers=workers))
            p.show("complete",final=True)
            print(folder/"report.md",flush=True)
        except BaseException as e:
            (folder/"stop.request").touch()
            p.done=count()
            p.show(f"stopped ({type(e).__name__}); completed fits saved",final=True)
            raise
        finally:
            if pool is not None:
                pool.shutdown(wait=True,cancel_futures=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,choices=range(1,9),default=3)
    parser.add_argument("--calibrate",action="store_true")
    args=parser.parse_args()
    run(args.workers,args.calibrate)
