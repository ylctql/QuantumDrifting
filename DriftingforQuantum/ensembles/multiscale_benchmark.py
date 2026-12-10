"""Paired multiscale comparison at eight qubits; resume by rerunning the command."""
import argparse
import hashlib
import itertools
import json
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

from benchmark import Progress, measure_peak, save
import numpy as np
import torch
from filelock import FileLock
from threadpoolctl import threadpool_limits

from data import dataset
from evaluation import write_csv
from models import EPS, Generator
from multiscale import MULTIPLIERS, RMS_FLOOR, loss
from scale_study import BATCH, CONFIG, LR, pauli_actions, score, train

ROOT = Path(__file__).resolve().parent
SHARED = ("scale_study.py","models.py","data.py","evaluation.py","benchmark.py")
TASKS = {"xxz": (8192,"less_local"), "phase_y": (2048,"broader")}
CHECKPOINTS = (400,1200)


def fingerprint(files):
    return hashlib.sha256(b"".join((ROOT/name).read_bytes() for name in files)).hexdigest()[:10]


def fit_multi(data, actions, config, seed, task):
    torch.manual_seed(seed+50000)
    model = Generator(256)
    opt = torch.optim.Adam(model.parameters(),lr=LR)
    rng = np.random.default_rng(seed+60000)
    source = torch.as_tensor(data["train"],dtype=torch.complex64)
    curve = {}
    started = time.perf_counter()
    for step in range(1,CHECKPOINTS[-1]+1):
        y = source[rng.integers(len(source),size=BATCH)]
        x = model.sample(BATCH)
        with torch.no_grad():
            ref = model.sample(BATCH)
        error = loss(x,ref,y,actions,config)
        opt.zero_grad(set_to_none=True)
        error.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
        opt.step()
        if step in CHECKPOINTS:
            curve[str(step)] = score(model,data["test"],task,seed)
    return dict(curve=curve,seconds=time.perf_counter()-started)


def run_pair(folder, archive, task, seed):
    copies, preset = TASKS[task]
    name = f"test-{task}-8-{copies}-{seed}"
    dest = folder/f"{name}.json"
    if dest.exists():
        return
    torch.set_num_threads(1)
    with threadpool_limits(1):
        t0 = time.perf_counter()
        if archive is None:
            data = dataset(task,8,seed,96,0,256,copies,folder/f"data-{name}.npz")
            arms = {}
        else:
            prev = json.loads((archive/f"{name}.json").read_text())
            if (prev["task"],prev["n"],prev["copies"],prev["seed"]) != (task,8,copies,seed):
                raise ValueError(f"Archived pairing differs for {name}")
            with np.load(archive/f"data-{name}.npz") as f:
                data = {k:f[k] for k in ("train","test","recon_fidelity")}
            arms = {"single":prev["methods"]["chosen"],"ar":prev["methods"]["ar"]}
        if data["train"].shape!=(96,256) or data["test"].shape!=(256,256):
            raise ValueError(f"Unexpected data dimensions for {name}")
        prep = time.perf_counter()-t0
        actions = pauli_actions(8)
        arms["multi"] = fit_multi(data,actions,CONFIG[preset],seed,task)
        if archive is None:
            arms["single"] = train(data,actions,"chosen",preset,seed,CHECKPOINTS,"test",task,8)
            arms["ar"] = train(data,actions,"ar","default",seed,CHECKPOINTS,"test",task,8)
        save(dest,dict(task=task,seed=seed,copies_per_state=copies,train_copies=96*copies,
                       model_copies=0,archive=str(archive) if archive else None,
                       data_seconds=prep,seconds=time.perf_counter()-t0,peak_mib=measure_peak(),
                       recon_fidelity=float(data["recon_fidelity"]),arms=arms))


def summarize(folder):
    rows = [json.loads(p.read_text()) for p in sorted(folder.glob("test-*.json"))]
    means, paired = [],[]
    for task in TASKS:
        cases = [r for r in rows if r["task"]==task]
        for step in CHECKPOINTS:
            values = {}
            for method in ("single","multi","ar"):
                scores = [r["arms"][method]["curve"][str(step)] for r in cases]
                values[method] = np.array([s["energy"] for s in scores])
                means.append(dict(task=task,step=step,method=method,seeds=len(cases),
                                  **{k:float(np.mean([s[k] for s in scores])) for k in scores[0]}))
            for ref in ("ar","single"):
                delta = values["multi"]-values[ref]
                dist = np.random.default_rng(1613).choice(delta,(20000,len(cases))).mean(1)
                lo,hi=np.quantile(dist,[.025,.975])
                paired.append(dict(task=task,step=step,comparison=f"multi_minus_{ref}",
                                   difference=float(delta.mean()),ci_low=float(lo),ci_high=float(hi),
                                   wins=int((delta<0).sum()),n=len(cases)))
    write_csv(folder/"summary.csv",means)
    write_csv(folder/"paired.csv",paired)
    lines = ["# 8 比特多尺度漂移", "", "主指标为 1,200 步后的留出能量距离，越低越好。",
             "", "|任务|种子数|单尺度漂移|多尺度漂移|原版吸引–排斥|", "|---|---:|---:|---:|---:|"]
    for task in TASKS:
        cells={r["method"]:r for r in means if r["task"]==task and r["step"]==1200}
        lines.append(f"|{task}|{cells['multi']['seeds']}|"
                     +"|".join(f"{cells[m]['energy']:.5f}" for m in ("single","multi","ar"))+"|")
    lines.extend(["","paired.csv 给出多尺度减去对照的配对差、逐项 95% 自助区间和胜出次数。",
                  "400 步作为中途检查。GHZ 的正相位比例和偏离均匀双峰的幅度见 summary.csv。"])
    tmp = folder/"report.tmp"
    tmp.write_text("\n".join(lines)+"\n",encoding="utf-8")
    tmp.replace(folder/"report.md")


def main(mode,workers):
    archive = ROOT/"results"/f"scale-scale-{fingerprint(SHARED)}" if mode=="paired" else None
    key = fingerprint((*SHARED,"multiscale.py","multiscale_benchmark.py"))
    folder = ROOT/"results"/f"multiscale-{mode}-{key}"
    folder.mkdir(parents=True,exist_ok=True)
    print(f"Results: {folder}",flush=True)
    seeds = tuple(range(3701,3709)) if archive else tuple(range(5701,5713))
    jobs = list(itertools.product(seeds,TASKS))
    with FileLock(str(folder/"active.lock"),timeout=0):
        if archive:
            setup=json.loads((archive/"protocol.json").read_text())
            choices=json.loads((archive/"choices.json").read_text())
            if (setup["lr"]!=LR or setup["batch"]!=BATCH or setup["checkpoints"]!=list(CHECKPOINTS)
                    or any(choices[t]!=preset for t,(_,preset) in TASKS.items())):
                raise ValueError("Archived experiment and current budget or single-scale controls differ")
        save(folder/"protocol.json",dict(mode=mode,seeds=seeds,tasks=TASKS,checkpoints=CHECKPOINTS,
             primary_step=1200,primary_comparison="multi_minus_ar",multipliers=MULTIPLIERS,
             rms_floor=RMS_FLOOR,exploration=EPS,optimizer="Adam",lr=LR,batch=BATCH,
             training_states=96,evaluation_states=256,workers=workers,archive=str(archive) if archive else None))
        remaining=[(s,t) for s,t in jobs if not (folder/f"test-{t}-8-{TASKS[t][0]}-{s}.json").exists()]
        progress=Progress(len(jobs)-len(remaining),len(jobs))
        progress.show("starting paired comparison")
        try:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                pending={pool.submit(run_pair,folder,archive,t,s):f"{t} seed {s}" for s,t in remaining}
                while pending:
                    ready,_=wait(pending,timeout=.6,return_when=FIRST_COMPLETED)
                    for f in ready:
                        f.result()
                        del pending[f]
                        progress.done+=1
                    if pending:
                        progress.show(f"8q training / evaluation: {next(iter(pending.values()))}")
            summarize(folder)
            progress.show("complete",final=True)
        except BaseException as exc:
            progress.show(f"stopped ({type(exc).__name__}); completed pairs saved",final=True)
            raise


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--mode",choices=("paired","confirm"),default="confirm")
    parser.add_argument("--workers",type=int,choices=(1,2,3,4),default=3)
    args=parser.parse_args()
    main(args.mode,args.workers)
