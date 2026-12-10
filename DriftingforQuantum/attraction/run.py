"""Run from PowerShell: python run.py --workers 6. Supports trial-level resume."""
import os
for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var]="1"
import argparse
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor,as_completed
from functools import lru_cache
from itertools import product
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from circuit import layout,latent,encoded,teacher,readout,pullback,marginal
from objectives import direction

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"
METHODS=("drift","mmd","sinkhorn","ratio")
TASKS=("clusters","curve")
SIZES=(6,8)
TEST=tuple(range(1201,1217))
TUNE=(301,302,303,304)
RATES=(.045,.12)
STEPS=80
CHECK=(0,10,20,40,60,80)
PROTOCOL=dict(primary="Unlabelled optimal matching W2 (per-observable RMS) of 128 exact feature outputs versus target, at 81920 training shots",
    signal="drift is Algorithm 2 and appendix A.6, diagonal excluded, normalized three-temperature fields, frozen target for every latent",
    tasks=TASKS,sizes=SIZES,training_latent="fresh continuous latents each update; 2048 clean, unpaired teacher observations per training dataset",
    evaluation="fixed independently drawn 128 latents for model and teacher, labels hidden from optimal assignment; separate training latents and dataset; also marginal bitstring TV",
    tuning=dict(seeds=TUNE,by="each size,task,method",grid="2 kernel settings x 2 learning rates, cosine decay to 10%, final W2"),
    test_seeds=TEST,shots="16 latents x (32 base shots + 2 shifts x 8 parameters x 2 shots) = 1024/step, 80 steps",
    controls="first 8 paired seeds: exact readout/gradients, 4x shots at same steps, same shots spread over 8 latents. Direction alignment with exact fields/gradients on same batches at steps 0,39,79.",
    secondary="single-readout output law using 32 shots per latent vs clean data; bitstring TV; checkpoints at 10/20/40/60; no secondary metric used for model selection",
    decision="Continue scaling if at least one task has >=20% lower mean final W2 than each of three baselines at both sizes and each paired pointwise 95% bootstrap interval excludes 0, and on the other task at both sizes mean W2 is within .03 of best baseline or better. Else examine noise or task-specific effects, no automatic hardware escalation.")


def rngs(n,t,seed,count):
    return [np.random.default_rng(x) for x in np.random.SeedSequence([877,n,TASKS.index(t),seed]).spawn(count)]


@lru_cache(maxsize=32)
def family(task,family_id):
    rng=np.random.default_rng(np.random.SeedSequence([44417,TASKS.index(task),family_id]))
    return teacher(task)+rng.uniform(-.55,.55,8),rng.uniform(.2,.5),rng.uniform(.32,.75),rng.uniform(-.8,.8)


def draw_latent(rng,b,task,family_id):
    if family_id<0:
        return latent(rng,b,task)
    _,weight,width,phase=family(task,family_id)
    if task=="clusters":
        return np.column_stack((np.where(rng.random(b)<weight,-1.,1.),rng.uniform(-width,width,(b,2))))
    t=rng.uniform(-np.pi,np.pi,b)
    return np.column_stack((np.cos(t),np.sin(t),np.cos(2*t+phase)))


@lru_cache(maxsize=16)
def target_data(n,task,seed,family_id=-1):
    _,signs,sub=layout(n)
    training,testing=rngs(n,task,seed,2)
    train_a=encoded(draw_latent(training,2048,task,family_id),n)
    ev=encoded(draw_latent(testing,128,task,family_id),n)
    dummy=np.empty((0,0,0))
    th=teacher(task) if family_id<0 else family(task,family_id)[0]
    target=readout(th,train_a,signs,sub,dummy,True)
    clean=readout(th,ev,signs,sub,dummy,True)
    bits=marginal(th,ev,layout(n)[0])
    return target,ev,clean,bits


def transport(x,y):
    c=cdist(x,y,"sqeuclidean")
    i,j=linear_sum_assignment(c)
    return float(np.sqrt(c[i,j].mean()))


def cosine(x,y):
    a=x.ravel(); b=y.ravel()
    return float(a@b/max(np.linalg.norm(a)*np.linalg.norm(b),1.e-16))


def trial(job):
    stage,n,task,m,seed,lr,scale=job
    exact=stage=="oracle"
    b=8 if stage=="batch8" else 16
    mul=4 if stage=="more" else 1
    base_shots=512*mul//b
    shift_shots=512*mul//(b*2*8)
    assert b*(base_shots+2*8*shift_shots)==1024*mul
    wp,signs,sub=layout(n)
    family_id=(seed-8000)//10 if stage=="transfer" else -1
    target,ev,clean,bits=target_data(n,task,seed,family_id)
    initial,zgen,dgen,forward,shift,eval_rng=rngs(n,task,seed+20000,6)
    theta=initial.normal(.15,.42,8)
    v=np.zeros(8); h=np.zeros(8)
    dummy=np.empty((0,0,0)); dummy_g=np.empty((0,0,0,0,0))
    eval_uniform=eval_rng.random((len(ev),32,n//2))
    records=[]; diags=[]
    for t in range(STEPS+1):
        if t in CHECK:
            x_eval=readout(theta,ev,signs,sub,dummy,True)
            physical=readout(theta,ev,signs,sub,eval_uniform,False)
            tv=.5*np.abs(marginal(theta,ev,wp)-bits).sum()
            records.append(dict(step=t,train_shots=0 if exact else 1024*mul*t,
                w2=transport(x_eval,clean),readout32_w2=transport(physical,clean),bit_tv=tv))
        if t==STEPS:
            break
        a=encoded(draw_latent(zgen,b,task,family_id),n)
        y=target[dgen.integers(0,len(target),b)]
        fr=dummy if exact else forward.random((b,base_shots,n//2))
        sr=dummy_g if exact else shift.random((8,2,b,shift_shots,n//2))
        x=readout(theta,a,signs,sub,fr,exact)
        field=direction(m,x,y,scale)
        g=pullback(theta,a,signs,sub,field,sr,exact)
        if stage in ("main","more","batch8") and seed in TEST[:8] and t in (0,39,79):
            x_true=readout(theta,a,signs,sub,dummy,True)
            ideal=direction(m,x_true,y,scale)
            g_true=pullback(theta,a,signs,sub,ideal,dummy_g,True)
            diags.append(dict(step=t,field_cos=cosine(field,ideal),grad_cos=cosine(g,g_true)))
        v=.9*v+.1*g; h=.999*h+.001*g*g
        rate=lr*(.1+.45*(1+np.cos(np.pi*t/(STEPS-1))))
        theta+=rate*(v/(1-.9**(t+1)))/(np.sqrt(h/(1-.999**(t+1)))+1.e-8)
    result=dict(zip(("stage","n","task","method","seed","lr","scale"),job))
    result.update(checkpoints=records,alignment=diags)
    return result


def run_batch(pool,jobs,name):
    path=OUT/(name+".jsonl")
    keys=("stage","n","task","method","seed","lr","scale")
    done={}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r=json.loads(line); done[tuple(r[k] for k in keys)]=r
    todo=[j for j in jobs if j not in done]
    print(f"{name}: {len(jobs)-len(todo)}/{len(jobs)} completed, {len(todo)} pending",flush=True)
    if not todo:
        return [done[j] for j in jobs]
    start=time.monotonic(); last=start
    futures=[pool.submit(trial,j) for j in todo]
    with path.open("a",encoding="utf8") as f:
        for count,fut in enumerate(as_completed(futures),1):
            r=fut.result(); f.write(json.dumps(r,allow_nan=False)+"\n"); f.flush()
            done[tuple(r[k] for k in keys)]=r
            now=time.monotonic()
            if now-last>(1 if sys.stdout.isatty() else 15) or count==len(todo):
                print(f"{name}: {len(jobs)-len(todo)+count}/{len(jobs)} | elapsed {now-start:.0f}s | ETA {(now-start)*(len(todo)-count)/count:.0f}s",
                      end="\r" if sys.stdout.isatty() and count<len(todo) else "\n",flush=True)
                last=now
    return [done[j] for j in jobs]


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--workers",type=int,default=6)
    args=ap.parse_args()
    OUT.mkdir(exist_ok=True)
    protocol=OUT/"protocol.json"
    contents=json.dumps(PROTOCOL,indent=2)
    if protocol.exists() and protocol.read_text()!=contents:
        raise RuntimeError("Protocol differs from stored run.")
    protocol.write_text(contents)
    from validate import validate
    print(validate(),flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        tune=[("tune",n,t,m,s,lr,k) for n,t,m,s,lr,k in product(SIZES,TASKS,METHODS,TUNE,RATES,range(2))]
        done=run_batch(pool,tune,"tune")
        params={}
        for n,t,m in product(SIZES,TASKS,METHODS):
            scores={}
            for r in done:
                if (r["n"],r["task"],r["method"])==(n,t,m):
                    scores.setdefault((r["lr"],r["scale"]),[]).append(r["checkpoints"][-1]["w2"])
            params[n,t,m]=min(sorted(scores),key=lambda key:np.mean(scores[key]))
        (OUT/"chosen.json").write_text(json.dumps({f"{n}/{t}/{m}":v for (n,t,m),v in params.items()},indent=2))
        jobs=[("main",n,t,m,s,*params[n,t,m]) for n,t,m,s in product(SIZES,TASKS,METHODS,TEST)]
        run_batch(pool,jobs,"main")
        controls=[(stage,n,t,m,s,*params[n,t,m]) for stage,n,t,m,s in product(("oracle","more","batch8"),SIZES,TASKS,METHODS,TEST[:8])]
        run_batch(pool,controls,"controls")
    print("All training, paired tests and controls complete.",flush=True)


if __name__=="__main__":
    try:
        main()
    except (KeyboardInterrupt,Exception) as e:
        print(f"Stopped ({type(e).__name__}): {e}. Completed trials saved.",flush=True)
        raise
