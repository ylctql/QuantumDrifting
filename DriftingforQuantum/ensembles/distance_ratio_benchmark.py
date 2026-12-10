"""Paired distance-kernel study; the two modes use disjoint archived seeds."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import itertools
import json
import time

from benchmark import Progress, save, measure_peak
from filelock import FileLock
from threadpoolctl import threadpool_limits
import numpy as np
import torch

from distance_ratio import distance_loss, ETA, FEATURE_WEIGHT
from evaluation import write_csv
from models import Generator, EPS
from multiscale_benchmark import CHECKPOINTS, ROOT, SHARED, TASKS, fingerprint
from scale_study import BATCH, LR, pauli_actions, score

PRIMARY = {"laplace_mid":("laplace",.05,ETA), "laplace_wide":("laplace",.2,ETA),
           "squared_mid":("squared",.05,ETA)}
SHORT = {"laplace_short":("laplace",.05,.02),"squared_short":("squared",.05,.02)}
ARMS = {**PRIMARY, **SHORT}


def fit(data, task, seed, shape, temp, step_size=ETA):
    torch.manual_seed(seed+50000)
    model = Generator(256)
    opt = torch.optim.Adam(model.parameters(),lr=LR)
    rng = np.random.default_rng(seed+60000)
    probe_rng = torch.Generator().manual_seed(seed+135000)
    train = torch.as_tensor(data["train"],dtype=torch.complex64)
    actions = pauli_actions(8)
    results = {}
    long_moves = 0
    start = time.perf_counter()
    for step in range(1,CHECKPOINTS[-1]+1):
        target = train[rng.integers(len(train),size=BATCH)]
        pred = model.sample(BATCH)
        with torch.no_grad():
            reference = model.sample(BATCH)
        err,long_count = distance_loss(pred,reference,target,actions,temp,shape,probe_rng,step_size)
        long_moves += long_count
        opt.zero_grad(set_to_none=True)
        err.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
        opt.step()
        if step in CHECKPOINTS:
            results[str(step)] = score(model,data["test"],task,seed)
            results[str(step)]["angle_over_pi_2_fraction"] = long_moves/(step*BATCH)
    return dict(curve=results,seconds=time.perf_counter()-start)


def base_name(task,seed):
    return f"test-{task}-8-{TASKS[task][0]}-{seed}"


def trial(out, archive, mode, task, seed, arm):
    name = base_name(task,seed)
    dest = out/f"{name}-{arm}.json"
    if dest.exists():
        return
    torch.set_num_threads(1)
    with threadpool_limits(1):
        prior = json.loads((archive/f"{name}.json").read_text())
        if (prior["task"],prior["seed"])!=(task,seed):
            raise ValueError(f"Incorrect control pair for {name}")
        with np.load(archive/f"data-{name}.npz") as f:
            data = {key:f[key] for key in ("train","test")}
        if data["train"].shape!=(96,256) or data["test"].shape!=(256,256):
            raise ValueError("Unexpected measurement or evaluation budget")
        controls = prior["arms"] if mode=="confirm" else prior["methods"]
        old_single = "single" if mode=="confirm" else "chosen"
        fit_result = fit(data,task,seed,*ARMS[arm])
        save(dest,dict(task=task,seed=seed,arm=arm,fit=fit_result,peak_mib=measure_peak(),
                       copies_per_state=TASKS[task][0],
                       controls={m:controls[old]["curve"] for m,old in (("ar","ar"),("previous",old_single))}))


def report(folder,seeds,arms):
    means,diffs = [],[]
    protocol=json.loads((folder/"protocol.json").read_text())
    prior_key=fingerprint((*SHARED,"multiscale.py","multiscale_benchmark.py"))
    prior_mode="confirm" if protocol["mode"]=="confirm" else "paired"
    multi_archive=ROOT/"results"/f"multiscale-{prior_mode}-{prior_key}"
    for task in TASKS:
        values = {m:{} for m in (*arms,"ar","previous","previous_multi")}
        for seed in seeds:
            prior=json.loads((multi_archive/f"{base_name(task,seed)}.json").read_text())
            values["previous_multi"][seed]=prior["arms"]["multi"]["curve"]
        for seed,arm in itertools.product(seeds,arms):
            f=folder/f"{base_name(task,seed)}-{arm}.json"
            r=json.loads(f.read_text())
            values[arm][seed]=r["fit"]["curve"]
            for m in ("ar","previous"):
                values[m][seed]=r["controls"][m]
        for step in CHECKPOINTS:
            scores={}
            for m,by_seed in values.items():
                samples=[by_seed[s][str(step)] for s in seeds]
                scores[m]=np.array([s["energy"] for s in samples])
                means.append(dict(task=task,steps=step,arm=m,seeds=len(seeds),
                                  **{k:float(np.mean([s[k] for s in samples])) for k in samples[0]}))
            comparisons = [(a,c) for a in arms for c in ("ar","previous","previous_multi")]
            contrasts = [("laplace_mid","squared_mid"),("laplace_wide","laplace_mid"),
                         ("laplace_short","squared_short"),("laplace_short","laplace_mid")]
            comparisons += [(a,c) for a,c in contrasts if a in arms and c in arms]
            for arm,control in comparisons:
                delta=scores[arm]-scores[control]
                lo,hi=np.quantile(np.random.default_rng(2631).choice(delta,(20000,len(seeds))).mean(1),[.025,.975])
                diffs.append(dict(task=task,steps=step,arm=arm,control=control,delta_mean=delta.mean(),
                                  ci_low=lo,ci_high=hi,wins=int((delta<0).sum()),seeds=len(seeds)))
    write_csv(folder/"summary.csv",means)
    write_csv(folder/"paired.csv",diffs)
    names={"previous":"原单尺度","previous_multi":"原多尺度","ar":"吸引–排斥","laplace_mid":"距离 0.05",
           "laplace_wide":"距离 0.20","squared_mid":"距离平方 0.05",
           "laplace_short":"距离 0.05 短步","squared_short":"距离平方 0.05 短步"}
    cols=["previous","previous_multi",*arms,"ar"]
    text=["# 距离负指数核的配对实验","","表中为 1,200 步后的平均误差，越低越好。",
          "","|任务|种子|"+"|".join(names[m] for m in cols)+"|","|---|---:|"+"---:|"*len(cols)]
    for task in TASKS:
        x={r["arm"]:r["energy"] for r in means if r["task"]==task and r["steps"]==1200}
        text.append(f"|{task}|{len(seeds)}|"+"|".join(f"{x[k]:.5f}" for k in cols)+"|")
    text.extend(["","原单尺度、原多尺度和吸引–排斥使用相同测量数据、初始化和更新预算下的存档结果。",
                 "paired.csv 为行方法减去对照的配对差。区间为逐项 95% bootstrap 区间。"])
    tmp=folder/"report.tmp"
    tmp.write_text("\n".join(text)+"\n",encoding="utf-8")
    tmp.replace(folder/"report.md")


def run(mode,workers):
    previous=(*SHARED,"multiscale.py","multiscale_benchmark.py")
    key=fingerprint((*previous,"distance_ratio.py","distance_ratio_benchmark.py"))
    arms={"screen":PRIMARY,"steps":SHORT,"confirm":ARMS}[mode]
    if mode!="confirm":
        archive=ROOT/"results"/f"scale-scale-{fingerprint(SHARED)}"
        seeds=tuple(range(3701,3704 if mode=="steps" else 3707))
    else:
        archive=ROOT/"results"/f"multiscale-confirm-{fingerprint(previous)}"
        seeds=tuple(range(5701,5713))
    out=ROOT/"results"/f"distance-ratio-{mode}-{key}"
    out.mkdir(parents=True,exist_ok=True)
    print(f"Results: {out}",flush=True)
    setup=json.loads((archive/"protocol.json").read_text())
    if (setup["batch"]!=BATCH or setup["lr"]!=LR or setup["checkpoints"]!=list(CHECKPOINTS)
            or not set(seeds).issubset(set(setup.get("seeds",setup.get("test_seeds",[]))))):
        raise ValueError("Archived protocol mismatch")
    jobs=list(itertools.product(seeds,TASKS,arms))
    with FileLock(str(out/"active.lock"),timeout=0):
        save(out/"protocol.json",dict(mode=mode,archive=str(archive),seeds=seeds,arms=arms,
             arm_fields=["kernel","temperature","geodesic_step"],primary_arm="laplace_short" if mode=="steps" else "laplace_mid",
             primary_step=1200,checkpoints=CHECKPOINTS,lr=LR,batch=BATCH,
             feature_weight=FEATURE_WEIGHT,haar_fraction=EPS,common_haar_anchors=BATCH,
             training_states=96,eval_states=256,tasks=TASKS))
        pending_jobs=[(s,t,a) for s,t,a in jobs if not (out/f"{base_name(t,s)}-{a}.json").exists()]
        progress=Progress(len(jobs)-len(pending_jobs),len(jobs))
        progress.show("starting paired training")
        try:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                pending={pool.submit(trial,out,archive,mode,t,s,a):f"{t} {a} seed {s}" for s,t,a in pending_jobs}
                while pending:
                    ready,_=wait(pending,timeout=.6,return_when=FIRST_COMPLETED)
                    for f in ready:
                        f.result()
                        del pending[f]
                        progress.done+=1
                    if pending:
                        progress.show(next(iter(pending.values())))
            report(out,seeds,arms)
            progress.show("complete",final=True)
        except BaseException as exc:
            progress.show(f"stopped ({type(exc).__name__}); completed runs saved",final=True)
            raise


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--mode",choices=("screen","steps","confirm"),default="confirm")
    parser.add_argument("--workers",type=int,choices=(1,2,3,4),default=3)
    args=parser.parse_args()
    run(args.mode,args.workers)
