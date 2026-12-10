"""Run from this folder. Requires NumPy, SciPy, PyTorch CPU and threadpoolctl."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from bench_data import (TASKS,SPECS,archive,geometry,official_sample,score,target,
                        training,unit,verify_weights)
from models import configurations,generate,train_checkpoints

ARMS = ("drift","register","mmd","ot")
SEEDS = {"dev":tuple(range(3101,3104)), "test":tuple(range(5101,5109))}
COMMIT = "afa16b893465aae07d5a4f669a44d18bc4016395"
def stamp():
    return {f:hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
            for f in ("benchmark.py","bench_data.py","models.py","protocol.md")}

def evaluate(task,outputs,refs):
    return np.mean([score(task,x,y) for x,y in zip(np.split(outputs,4),refs,strict=True)],axis=0).tolist()

def key_for(arm,cfg,step):
    return json.dumps([arm,list(cfg),step],separators=(",",":"))

def run_one(repo,out,stage,task,seed):
    torch.set_num_threads(1)
    with threadpool_limits(1):
        path = Path(out)/f"{stage}-{task}-{seed}.json"
        lock = Path(out)/"selection.json"
        selection = json.loads(lock.read_text())["selected"][task] if stage=="test" else {}
        signature = {"files":stamp(),"selection":selection,"commit":COMMIT}
        if path.exists():
            if json.loads(path.read_text())["signature"] != signature:
                raise RuntimeError(f"snapshot changed: use a fresh results folder ({path})")
            return "cached"
        start = time.perf_counter()
        rng = lambda offset: np.random.default_rng(seed+100003*offset)
        data = training(repo,task,rng(1))
        validation = target(task,rng(2),400).reshape(4,100,-1)
        scores,usage = {},{}
        for arm in ARMS:
            for cfg in configurations(arm):
                stops = (60,120,240)
                if stage=="test":
                    _,chosen,step = json.loads(selection[arm])
                    if tuple(chosen)!=cfg:
                        continue
                    stops = (step,)
                for step,model,stats in train_checkpoints(arm,cfg,data,seed,stops):
                    key = key_for(arm,cfg,step)
                    scores[key] = evaluate(task,generate(model,rng(3),400),validation)
                    usage[key] = stats
        for name in ("neighbor","replay","gaussian"):
            for k in ((1,4) if name=="neighbor" else (1,)):
                key = key_for(name,(k,),0)
                if stage=="dev" or key==selection[name]:
                    scores[key] = evaluate(task,geometry(name,data,k,rng(4),400),validation)
        if stage=="test":
            scores["truth"] = evaluate(task,target(task,rng(5),400),validation)
            scores["QuDDPM"] = evaluate(task,official_sample(repo,task,rng(6),400),validation)
            archives = {"QuDDPM_archive":archive(repo,task)[0]}
            if task=="cluster2":
                for name,folder in (("QuDT","qdt"),("QuGAN","qgan")):
                    p, = (Path(repo)/"data"/folder).glob("*test[Gg]en*.npy")
                    a = np.load(p,allow_pickle=False)
                    archives[name] = a[0] if a.ndim==3 else a
            for name,states in archives.items():
                picks = rng(7)
                outputs = np.vstack([states[picks.choice(len(states),100,replace=False)] for _ in range(4)])
                scores[name] = evaluate(task,unit(outputs.astype(complex)),validation)
        record = {"signature":signature,"task":task,"seed":seed,"stage":stage,"scores":scores,"usage":usage,
                  "seconds":round(time.perf_counter()-start,3)}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record,allow_nan=False),encoding="utf8")
        tmp.replace(path)
        return "ok"

def select(out):
    chosen = {}
    for task in TASKS:
        rows = [json.loads((out/f"dev-{task}-{s}.json").read_text()) for s in SEEDS["dev"]]
        if any(r["signature"]["files"] != stamp() for r in rows):
            raise RuntimeError("development files do not match current implementation")
        means = {k:np.mean([r["scores"][k][0] for r in rows]) for k in rows[0]["scores"]}
        chosen[task] = {arm:min((k for k in means if json.loads(k)[0]==arm),key=means.get)
                        for arm in (*ARMS,"neighbor","replay","gaussian")}
    return {"selected":chosen,"files":stamp()}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("dev","test","verify"))
    p.add_argument("repo",type=Path)
    p.add_argument("--out",type=Path,default=Path("results"))
    p.add_argument("--workers",type=int,default=3)
    a = p.parse_args()
    import subprocess
    head = subprocess.check_output(["git","-C",str(a.repo),"rev-parse","HEAD"],text=True).strip()
    if head != COMMIT: raise ValueError("wrong public model revision")
    if a.stage=="verify":
        with threadpool_limits(1):
            print(json.dumps({t:verify_weights(a.repo,t) for t in TASKS}))
        return
    a.out.mkdir(parents=True,exist_ok=True)
    lock = a.out/"selection.json"
    if a.stage=="test" and json.loads(lock.read_text())["files"] != stamp():
        raise RuntimeError("test requires matching locked development selection")
    tasks = [(t,s) for s in SEEDS[a.stage] for t in TASKS]
    started = time.monotonic()
    def progress(done):
        elapsed = time.monotonic()-started
        eta = f" ETA {elapsed*(len(tasks)-done)/done:.0f}s" if done else ""
        line = f"{a.stage}: {done}/{len(tasks)}; elapsed {elapsed:.0f}s{eta}"
        print(line,end="\r" if sys.stderr.isatty() and done<len(tasks) else "\n",file=sys.stderr,flush=True)
    try:
        progress(0)
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            futures = [pool.submit(run_one,str(a.repo),str(a.out),a.stage,t,s) for t,s in tasks]
            for done,f in enumerate(as_completed(futures),1):
                f.result()
                if sys.stderr.isatty() or done%5==0 or done==len(tasks): progress(done)
        if a.stage=="dev":
            new = select(a.out)
            if lock.exists() and json.loads(lock.read_text())!=new: raise RuntimeError("lock mismatch")
            lock.write_text(json.dumps(new,indent=2),encoding="utf8")
    except (KeyboardInterrupt,Exception):
        print(f"{a.stage} interrupted or failed; completed receipts kept in {a.out}",file=sys.stderr)
        raise

if __name__=="__main__":
    main()

