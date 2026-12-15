"""Synthetic controls, timing and deterministic replay for NATIVE-027."""
import multiprocessing as mp
import os
from pathlib import Path
import statistics
import tempfile
import time

import numpy as np
import psutil
from scipy.stats import poisson
from curve_progress import Progress
from scale_chain import gradient, paired


def check(f,dest):
    maxerr=0.
    for n in (5,8):
        seed,p,q,ws=f.scenario(n,2,"check_seed")
        x=q.design(f.rng_for(*seed,19),8)
        a,b=[f.Meter(p,q,(*seed,1),200000) for j in range(2)]
        r,t=[f.rng_for(*seed,2) for j in range(2)]
        unit=f.OLD["spec"]["units"][str(n)]
        for col in (0,n,2*n,6*n-3):
            u,v=f.finite(a,x,col,r)
            g=gradient("qdm",b,x,col,t)
            np.testing.assert_allclose(u-v,g,atol=1e-15,rtol=0)
            assert a.bill()==b.bill() and a.shifts==b.shifts
            hold=f.triple(seed,p,q,192)
            targets,z1,z2=hold
            bank=p.draw(f.rng_for(*seed,23),8*128)
            ref=f.reference(x,q,bank,n,col)
            der=f.score_derivatives(q,hold,n,col,unit)
            h=1e-5
            for i in range(4):
                def value(d):
                    w=q.weights.copy()
                    w[i,col]+=d
                    y=z1@w
                    c=1-np.sqrt(1-paired(y,targets,n)).mean()
                    b=1-np.sqrt(1-paired(y,z2@w,n)).mean()
                    a=np.repeat(x@w,128,axis=0)
                    logz=np.log(np.exp(2*(paired(a,bank,n).reshape(8,128)-1)).mean(axis=1)).mean()
                    return np.array([c,(2*c-b)/unit,logz])
                err=abs((value(h)-value(-h))/(2*h)-np.r_[der[:,i],ref[i]]).max()
                maxerr=max(maxerr,float(err))
        assert maxerr<1e-7 and poisson.sf(120,2)<1e-155
    key,snaps=f.task((5,0,"check_seed","cpu"))
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        folder=Path(tmp)
        f.save(folder,"test",key,snaps)
        f.batch(None,folder,"test",[key],"check_seed","cpu","Reuse")
        assert f.load(folder,"test",key)==snaps
        obj=f.io.read(f.path(folder,key))
        obj["body"]["snapshots"][0]["panels"][0]["T"]+=1
        f.base.atomic(f.path(folder,key),f.io.canonical(obj))
        try:
            f.load(folder,"test",key)
        except ValueError:
            pass
        else:
            raise ValueError("Corruption accepted")
    return dict(derivative_error=maxerr,poisson_tail=float(poisson.sf(120,2)),
                bill_equal=True,gradient_equal=True,resumed=True,bad_receipt_rejected=True)


def warm(x):
    a=np.ones((3,28))
    paired(a,a,5)
    from scale_chain import distance
    distance(a,a,5,True)
    time.sleep(.08)
    return os.getpid()


def compare(old,now):
    worst=0.
    for k in now:
        for a,b in zip(old[k],now[k]):
            if a["bill"]!=b["bill"] or a["shifts"]!=b["shifts"] or a["blocks"]!=b["blocks"]:
                raise ValueError("Changed stochastic path")
            for p,q in zip(a["panels"],b["panels"]):
                worst=max(worst,max(abs(p[z]-q[z]) for z in p))
    if worst>1e-10:
        raise ValueError("Incompatible score")
    return worst


def bench(f,dest):
    gpu_start=time.perf_counter()
    backends=["cpu"]
    meta=dict(logical=psutil.cpu_count(),physical=psutil.cpu_count(False),
              ram_free=psutil.virtual_memory().available,cpu=psutil.cpu_percent(.2))
    try:
        import torch
        if not torch.cuda.is_available():
            raise ValueError("CUDA unavailable")
        for n in (5,8):
            cpu=f.panels(n,0,"timing_seed","cpu")
            gpu=f.panels(n,0,"timing_seed","cuda")
            err=max(abs(p[k]-q[k]) for x,y in zip(cpu,gpu) for p,q in zip(x,y) for k in p)
            if err>1e-10:
                raise ValueError(f"GPU panel error {err}")
        meta.update(device=torch.cuda.get_device_name(),cuda_free=torch.cuda.mem_get_info()[0])
        backends.append("cuda")
    except Exception as exc:
        meta["cuda_error"]=str(exc)[:250]
    meta["cuda_init"]=time.perf_counter()-gpu_start
    keys=[(n,i) for i in range(4) for n in (8,7,6,5)]
    first=None
    measures=[]
    ctx=mp.get_context("spawn")
    host=psutil.Process()
    with Progress("Benchmark",6*len(backends)*len(keys)) as bar:
        for j,workers in enumerate((8,12,16,16,12,8)):
            start=time.perf_counter()
            with ctx.Pool(workers,initializer=f.base.init_worker) as pool:
                active=len(set(pool.map(warm,range(4*workers),chunksize=1)))
                ready=time.perf_counter()-start
                # Identical workload, inverse order on the return sweep.
                for backend in (backends if j%2==0 else backends[::-1]):
                    with tempfile.TemporaryDirectory(dir=dest) as tmp:
                        folder=Path(tmp)
                        begin=time.perf_counter()
                        f.batch(pool,folder,"timing",keys,"timing_seed",backend,"Timing",bar)
                        results={k:f.load(folder,"timing",k) for k in keys}
                        elapsed=time.perf_counter()-begin
                        worst=compare(first or results,results)
                        if not first:
                            first=results
                        ram=sum(getattr(x.memory_info(),"peak_wset",x.memory_info().rss)
                                for x in [host]+host.children() if x.is_running())
                        measures.append(dict(workers=workers,backend=backend,warm_pids=active,
                            startup=ready,elapsed=elapsed,projected=ready+elapsed*96/len(keys)
                            +(meta["cuda_init"] if backend=="cuda" else 0),max_error=worst,
                            peak_ram=ram,peak_vram=(torch.cuda.max_memory_reserved() if backend=="cuda" else 0),
                            reads=sum(v["bill"]["inverse"] for row in results.values() for v in row)))
    rank=[]
    for w in (8,12,16):
        for b in backends:
            times=[v["projected"] for v in measures if v["workers"]==w and v["backend"]==b]
            rank.append(dict(workers=w,backend=b,estimate=statistics.median(times),range=sorted(times)))
    rank.sort(key=lambda v:v["estimate"])
    best=rank[0]
    # Choose the lowest-footprint configuration within overlapping measurement ranges and 5%.
    tied=[v for v in rank if v["estimate"]<=best["estimate"]*1.05 and v["range"][0]<=best["range"][1]]
    pick=min(tied,key=lambda v:(v["backend"]!="cpu",v["workers"]))
    return dict(selection={k:pick[k] for k in ("workers","backend")},candidates=rank,hardware=meta,measures=measures)


def execute(f,action,dest,tag):
    if action=="check":
        result=check(f,dest)
        f.io.publish(dest/f"check-{tag}.json",result)
        print(result)
    else:
        if not (dest/f"check-{tag}.json").is_file():
            raise ValueError("Run check first")
        result=bench(f,dest)
        f.io.publish(dest/f"selection-{tag}.json",result)
        print(result["selection"],result["hardware"],result["candidates"])
