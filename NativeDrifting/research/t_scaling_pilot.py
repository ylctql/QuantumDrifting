"""NATIVE-026: pre-study resource check only, never used as formal trajectories."""
import multiprocessing as mp
import os
import time

import qdm_scaling as old
import numpy as np
from curve_progress import Progress
from scale_chain import models, paired, distance, rng_for, advance
from ensemble_score import calibrated_error, similarity, within

io = old.io
REF = "runs/NATIVE-025/9c7091262fd5b130/calibration.json"
DIGEST = "1e00260d9ff5eb72adc918f42edd1b2b109cf9351f7dbf4aa99695b758e4c56a"
SPEC = dict(rates={"qdm":.03,"ot":.15},batch={"qdm":8,"ot":4})


def calibration():
    path = io.project_file(REF)
    if io.digest(path.read_bytes()) != DIGEST:
        raise ValueError("NATIVE-025 calibration changed")
    return {int(n):v["baseline"] for n,v in io.read(path).items()}


class Panels:
    """Held-out draws. Leave training and optimizer state untouched."""
    def __init__(self, seed, n, baseline, size=128):
        p, q = models(seed, n)
        self.baseline, self.n = baseline,n
        self.data=[]
        for j in range(2):
            a = p.draw(rng_for(*seed,61,j),size)
            x = q.design(rng_for(*seed,62,j),size)
            self.data.append((a, x, 1-distance(a,a,n,True)))

    def score(self, weights):
        out = []
        for a,x,aa in self.data:
            b=x @ weights
            bb = 1-distance(b,b,self.n,True)
            ab = 1-distance(a,b,self.n,False)
            d = aa+bb-2*ab
            out.append(dict(T=d/self.baseline,R=d/(aa+bb),A=aa,B=bb,C=ab))
        return out


def cross_check():
    ref = calibration()
    worst=0.
    for n in ref:
        seed = (260535,n,0)
        p, q = models(seed,n)
        panels=Panels(seed,n,ref[n],20)
        for weights in (p.weights,q.weights):
            for (a,x,_),s in zip(panels.data, panels.score(weights)):
                b=x @ weights
                def f(u,v):
                    return paired(np.repeat(u,len(v),axis=0),np.tile(v,(len(u),1)),n).reshape(len(u),len(v))
                pp,qq,pq=f(a,a),f(b,b),f(a,b)
                a0,b0,c0=within(similarity(pp)),within(similarity(qq)),float(similarity(pq).mean())
                worst=max(worst,abs(s["T"]-calibrated_error(pp,qq,pq,ref[n])),
                          abs(s["R"]-(a0+b0-2*c0)/(a0+b0)))
    if worst>1e-10:
        raise ValueError("Independent T/R comparison")
    return worst


def pilot(job):
    n,i=job
    seed=(260434,n,i)
    ref=calibration()
    start=time.perf_counter()
    panels=Panels(seed,n,ref[n])
    prev=None
    path=[]
    for k in range(18,24):
        tick=time.perf_counter()
        prev=advance(SPEC,seed,n,"qdm",2**k,prev)
        dt=time.perf_counter()-tick
        old.check_bill(prev["executed"],n)
        if prev["executed"]["inverse"]!=2**k:
            raise ValueError("Budget mismatch")
        a=panels.score(np.asarray(prev["weights"]))
        path.append(dict(cap=2**k,steps=prev["updates"],T=[s["T"] for s in a],R=[s["R"] for s in a],
                         train=dt,executed=prev["executed"],paid=prev["paid"]))
    return dict(n=n,i=i,seconds=time.perf_counter()-start,path=path)


if __name__=="__main__":
    jobs=[(n,0) for n in calibration()]+[(4,1),(6,1),(8,1)]
    folder=io.ROOT/"runs/NATIVE-026/pilot"
    folder.mkdir(parents=True,exist_ok=True)
    files=[REF,"research/t_scaling_pilot.py","research/notes/NATIVE-026-pilot.md",
           "experiments/scale_chain.py","experiments/ensemble_score.py","experiments/shared_training.py",
           "experiments/shared_circuits.py","experiments/distill_circuits.py","research/qdm_scaling.py",
           "research/scaling_analysis.py","research/curve_progress.py","research/run.py"]
    meta=old.manifest(dict(card="NATIVE-026-pilot",files=files,packages=["numpy","scipy","numba","llvmlite"]))
    folder=folder/io.digest(io.canonical(meta))[:16]
    folder.mkdir(exist_ok=True)
    io.publish(folder/"manifest.json",meta)
    print("Pilot only",folder,"max error",cross_check(),flush=True)
    start=time.perf_counter()
    todo=[j for j in jobs if not (folder/("n%d-t%d.json"%j)).exists()]
    if todo:
        with Progress("Pilot 8M",len(jobs),len(jobs)-len(todo)) as bar:
            with mp.get_context("spawn").Pool(12,initializer=old.init_worker) as pool:
                it=pool.imap_unordered(pilot,todo)
                while True:
                    try:
                        row=it.next(.3)
                    except mp.TimeoutError:
                        bar.show()
                        continue
                    except StopIteration:
                        break
                    io.publish(folder/("n%d-t%d.json"%(row["n"],row["i"])),row)
                    bar.advance()
    print("Batch seconds",time.perf_counter()-start)
    for j in sorted(jobs):
        item=io.read(folder/("n%d-t%d.json"%j))
        print(j,round(item["seconds"],2),[round(max(p["T"]),3) for p in item["path"]])
