"""Reuse the five-row benchmark's trainers and selection grid for the four-qubit row."""
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):os.environ[key]="1"
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
import json
import time
from common import ROOT,PRIOR,DEV,TEST,rng,states,summary,save
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from models import configurations,train_checkpoints,generate
from atlas import chart_stats,fit,draw,physics
from bench_data import geometry

ARMS=("register","drift","mmd","ot","frozen")
def version():
    h=hashlib.sha256()
    for f in (ROOT/"common.py",ROOT/"protocol.md",ROOT/"run_generators.py",PRIOR/"models.py",PRIOR/"atlas.py",PRIOR/"bench_data.py"):
        h.update(f.read_bytes())
    return h.hexdigest()
def candidates():
    for config in configurations("register"):
        yield "original_register",list(config),(60,120,240)
    for arm in ARMS:
        for k in (1,8):
            for beta in ((0,) if arm in ("ot","frozen") else (2,8)):
                yield arm,[k,beta],(0,) if arm=="frozen" else (20,80)
def run_one(stage,seed):
    torch.set_num_threads(1)
    data=states(seed,1,100);ref=states(seed,2,400)
    path=ROOT/"raw"/f"gen-{stage}-{seed}.json"
    locked={} if stage=="dev" else json.loads((ROOT/"selection.json").read_text())["selected"]
    signature=version()
    if path.exists():
        r=json.loads(path.read_text())
        if (r["signature"],r["lock"])!=(signature,locked):raise ValueError("changed generator lock")
        return
    scores={}
    with threadpool_limits(1):
        charts={k:chart_stats(data,k) for k in (1,8)}
        for arm,cfg,steps in candidates():
            if stage=="test":
                _,selected,last=json.loads(locked[arm])
                if selected!=cfg:continue
                steps=(last,)
            if arm=="original_register":
                seq=((i,generate(net,rng(seed,3),400)) for i,net,stats in train_checkpoints("register",tuple(cfg),data,seed,steps))
            else:
                k,beta=cfg
                seq=((i,draw(net,rng(seed,3),400)) for i,net in fit(arm,beta,charts[k],data,seed,steps))
            for step,x in seq:
                scores[json.dumps([arm,cfg,step])]=summary(x,ref)
        if stage=="test":
            for name in ("gaussian","replay","neighbor"):
                scores[name]=summary(geometry(name,data,1,rng(seed,5),400),ref)
            scores["physics"]=summary(physics("cluster4",data,rng(seed,6),400),ref)
            scores["truth"]=summary(states(seed,30,400),ref)
            scores["target_F0"]=float((abs(ref[:,0])**2).mean())
    save(path,{"seed":seed,"signature":signature,"lock":locked,"scores":scores})
def main():
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("dev","test"));p.add_argument("--workers",type=int,default=3)
    a=p.parse_args();start=time.monotonic()
    seeds=DEV if a.stage=="dev" else TEST
    if a.stage=="test" and json.loads((ROOT/"selection.json").read_text())["signature"]!=version():raise ValueError("test requires locked development")
    with ProcessPoolExecutor(a.workers) as ex:
        tasks=[ex.submit(run_one,a.stage,seed) for seed in seeds]
        for i,f in enumerate(as_completed(tasks),1):
            f.result()
            if i%3==0 or i==len(tasks):print(f"{a.stage}: {i}/{len(tasks)}, elapsed {time.monotonic()-start:.0f}s",flush=True)
    if a.stage=="dev":
        rows=[json.loads((ROOT/"raw"/f"gen-dev-{s}.json").read_text())["scores"] for s in DEV]
        means={k:float(np.mean([r[k]["ot"] for r in rows])) for k in rows[0]}
        locked={arm:min((k for k in means if json.loads(k)[0]==arm),key=means.get) for arm in ("original_register",*ARMS)}
        lockpath=ROOT/"selection.json"
        value={"signature":version(),"selected":locked}
        if lockpath.exists() and value!=json.loads(lockpath.read_text()):raise ValueError("lock mismatch")
        save(lockpath,value)
if __name__=="__main__":main()

