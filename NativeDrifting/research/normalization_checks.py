"""Independent checks and matched host timing only. No formal trajectory seeds."""
from concurrent.futures import wait
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import statistics
from tempfile import TemporaryDirectory
import time

import numpy as np
import psutil

from shared_training import bell_success
from shared_circuits import circuits, rng_for, features
import local_drift as d
from curve_progress import Progress


def dense(q, y, n):
    rel = q.conj().T @ y
    f = abs(rel.trace()/2**n)**2
    pairs = []
    for j in range(n):
        bit = 1 << (n-1-j)
        idx = np.arange(2**n)
        u = idx[(idx & bit)==0]
        part = rel[np.ix_(u,u)]+rel[np.ix_(u+bit,u+bit)]
        pairs.append(np.sum(abs(part)**2)/(2*2**n))
    return f, np.array(pairs)


def reference(cfg, n, col, mode, alpha):
    """Independent dense single step, including hidden event draws and RNG ordering."""
    root = (cfg["seed"],n,321,col)
    p,q = d.models(root,n)
    def streams():
        return [rng_for(*root,i+10) for i in range(6)]
    local = mode == "local"
    bill = np.zeros((2,len(d.FIELDS)), np.int64)
    rem, grad = d.step(p.weights,q.weights,n,col,local,alpha,*streams(),100000,bill)
    z, teacher, student, prop, toss, bits = streams()
    design = features(z.random((8,3)),4)
    x = design @ q.weights
    width = 3*n-1
    layer, g = divmod(col,width)
    keep = [g%n] if g<2*n else [g%n, g%n+1]
    affected = [j for j in range(n) if min(abs(j-k) for k in keep)<=layer]
    shift = np.eye(2*width)[col]*np.pi/2
    query = [circuits(x+sign*shift,n) for sign in (0,1,-1)]
    paid = np.zeros_like(bill)
    raw = np.zeros((2,8))
    for side,(src,gen) in enumerate(((p,teacher),(q,student))):
        b = {k:0 for k in d.FIELDS}
        for i in range(8):
            for _ in range(4):
                j = 0
                while True:
                    j += 1
                    b["handles"] += 1
                    b["retry"] += int(j>1)
                    y = circuits(src.draw(gen,1),n)[0]
                    k = prop.poisson(2.)
                    if k<=120:
                        f,sites = dense(query[0][i],y,n)
                        b["screen"] += k
                        b["peak"] = max(k,b["peak"])
                        if np.all(bits.random(k)<(sites.mean() if local else f)):
                            b["accepted"] += 1
                            b["shifts"] += 8
                            b["peak"] = max(k+8,b["peak"])
                            for index,sign in ((1,1),(2,-1)):
                                f,sites = dense(query[index][i],y,n)
                                prob = sites[affected].mean() if local else f
                                raw[side,i] += sign*np.count_nonzero(bits.random(4)<prob)/16
                            break
                    else:
                        b["over_cap"] += 1
                    b["rejected"] += 1
                    if alpha==0 or (alpha<1 and toss.random()>=(j-1+alpha)/j):
                        b["zero"] += 1
                        break
        paid[side] = [b[k] for k in d.FIELDS]
    ref = design.T @ (raw[0]-raw[1])*(len(affected) if local else 1)/8
    np.testing.assert_array_equal(bill,paid)
    assert 100000-rem == paid[:,:2].sum()
    return float(abs(ref-grad).max())


def numerics(cfg):
    err = panel_err = diff = 0.
    positions = 0
    with Progress("Dense Bell / gradients",4) as progress:
        for n in cfg["widths"]:
            rng = rng_for(cfg["seed"],n,0)
            x,y = rng.normal(size=(2,6*n-2))
            target = circuits(y[None],n)[0]
            for j,shift in enumerate(np.eye(len(x))*np.pi/2):
                pairs=[]
                for u in (x+shift,x-shift):
                    f,p=dense(circuits(u[None],n)[0],target,n)
                    direct = [d.site_success(u,y,n,i) for i in range(n)]
                    err=max(err,abs(f-d.overlap(u,y,n)),float(abs(p-direct).max()))
                    pairs.append(p)
                a,b = d.region(n,j)
                err=max(err,abs(np.delete(pairs[0]-pairs[1],np.arange(a,b))).max(initial=0.))
                positions+=1
            seed=(cfg["seed"],n,0)
            panel=d.Panels(*seed,16)
            _,student=d.models(seed,n)
            for (angles,design,_),row in zip(panel.data,panel.score(student.weights)):
                a,b=circuits(angles,n),circuits(design@student.weights,n)
                def sim(l,r,self_pair):
                    f=abs(np.einsum("aij,bij->ab",l.conj(),r)/2**n)**2
                    if self_pair:
                        f=f[~np.eye(len(f),dtype=bool)]
                    return (1-np.sqrt(1-f)).mean()
                A,B,C=sim(a,a,True),sim(b,b,True),sim(a,b,False)
                D=A+B-2*C
                panel_err=max(panel_err,max(abs(row[k]-v) for k,v in zip("ABCDR",(A,B,C,D,D/(A+B)))))
            progress.advance()
            for mode in cfg["modes"]:
                for j,alpha in enumerate(cfg["alphas"]):
                    col=[0,4*n-1,6*n-3][j]
                    diff=max(diff,reference(cfg,n,col,mode,float(alpha)))
            progress.advance()
    if max(err,panel_err,diff)>1e-10:
        raise ValueError("Inconsistent simulator")
    return dict(gates=positions,max_born_error=float(err),max_score_error=float(panel_err),
                max_step_error=diff,step_bills_matched=12)


def validate(app, cfg, sig, target):
    quality = numerics(cfg)
    small = dict(cfg,teachers=2,replicas=2,total=[0,4096,8192,16384],steps=[2,5],teacher=[1024],panel=12,bootstrap=200)
    with TemporaryDirectory(dir=target) as tmp:
        folder = Path(tmp)
        paths = app.keys(small)
        with Progress("Budget cuts / restart",len(paths)) as progress:
            for i,key in enumerate(paths):
                app.work(folder,sig,small,key,False)
                state=app.load(folder,sig,small,key)
                if i==0:
                    assert app.available(folder,sig,small)==paths[1:]
                    app.work(folder,sig,small,key,True)
                if key[1:3]==(0,0):
                    for index,cap in enumerate(small["total"][1:-1],1):
                        short = d.train(dict(small,total=[0,cap]),key)
                        point = state["points"]["total"][index]
                        assert all(point[k]==v for k,v in short["points"]["total"][-1].items())
                        assert short["executed"]["inverse"] == cap
                progress.advance()
        assert not app.available(folder,sig,small)
        app.finish(folder,sig,small)
        app.finish(folder,sig,small,True)
        path=app.file_for(folder,paths[0])
        item=app.io.read(path)
        item["body"]["state"]["executed"]["teacher"] += 1
        path.write_bytes(app.io.canonical(item))
        try:
            app.load(folder,sig,small,paths[0])
        except ValueError:
            pass
        else:
            raise ValueError("Corrupt receipt accepted")
    quality.update(seed=small["seed"],signature=sig,short_paths=len(paths),
                   resume=True,detected_corruption=True,short_prefix_cuts=24)
    return quality


def rss_mb():
    parent = psutil.Process()
    return {p.pid:p.memory_info().rss/(1024**2) for p in [parent]+parent.children(recursive=True)
            if p.is_running()}


def bench(app,sig,cfg,folder):
    trial = dict(cfg,teachers=4,replicas=1,total=[0,32768,65536,131072],steps=[32],teacher=[32768])
    keys=app.keys(trial)
    options=[("threads",8),("threads",16),("processes",8),("processes",12),("processes",16)]
    report=dict(signature=sig,seed=cfg["seed"],initial_memory=psutil.virtual_memory().available,
                cpu_load=psutil.cpu_percent(.25), measured_paths=len(keys),runs=[],warm_seconds={})
    if report["initial_memory"] < 12*2**30 or report["cpu_load"]>60:
        raise RuntimeError("Wait for competing loads to finish before timing")
    baseline=None
    candidates={}
    with ExitStack() as stack, Progress("Startup + interleaved CPU timing",len(options)*(3*len(keys)+1)) as bar:
        app.warm()
        pool={}
        for kind,num in options:
            name=f"{kind}-{num}"
            if psutil.virtual_memory().available < 5*2**30:
                raise MemoryError("Need free memory for matched warm pools")
            start=time.perf_counter()
            current=stack.enter_context(app.executor(kind,num))
            pool[name]=current
            # All pools are warmed before timing. Only one is working at a time.
            ids = set()
            pending = [current.submit(app.warm) for _ in range(num)]
            ids.update(f.result() for f in pending)
            report["warm_seconds"][name]=time.perf_counter()-start
            report.setdefault("warmed_pids",{})[name]=sorted(ids)
            bar.advance()
        for i in range(3):
            order = [0,1,2,3,4] if i==0 else [4,3,2,1,0] if i==1 else [2,4,0,3,1]
            for index in order:
                kind,num=options[index]
                name=f"{kind}-{num}"
                with TemporaryDirectory(dir=folder) as tmp:
                    start=time.perf_counter()
                    jobs=[pool[name].submit(app.work,Path(tmp),sig,trial,k,False) for k in keys]
                    remaining=set(jobs)
                    peak=0
                    min_free=psutil.virtual_memory().available
                    while remaining:
                        done,remaining=wait(remaining,timeout=.08,return_when=app.FIRST_COMPLETED)
                        for f in done:
                            f.result()
                        bar.advance(len(done),len(done))
                        snap=rss_mb()
                        peak=max(peak,sum(v for pid,v in snap.items()
                                          if pid==os.getpid() or pid in report["warmed_pids"][name]))
                        min_free=min(min_free,psutil.virtual_memory().available)
                    elapsed=time.perf_counter()-start
                    values=[f.result() for f in jobs]
                    fingerprints=[v["digest"] for v in values]
                    if baseline is None:
                        baseline=fingerprints
                    if fingerprints!=baseline or min_free < 2*2**30:
                        raise RuntimeError("Numerical or resource mismatch / inadequate headroom")
                    tr,sc,wr=[sum(v[k] for v in values) for k in ("train","score","receipt")]
                    # Reweight each phase separately. Fixed grid in the main study.
                    train_factor=cfg["total"][-1]/trial["total"][-1]
                    panels=lambda c:sum(len(c[k]) for k in ("total","steps","teacher"))
                    score_factor=panels(cfg)/panels(trial)
                    mult=len(app.keys(cfg))/len(keys)
                    estimate=mult*elapsed*(tr*train_factor+(sc+wr)*score_factor)/(tr+sc+wr)
                    row=dict(name=name,round=i+1,wall=elapsed,worker_train=tr,worker_score=sc,
                        worker_receipts=wr,peak_mb=peak,free_min=min_free,
                        estimate=estimate+report["warm_seconds"][name],values=values)
                    report["runs"].append(row)
                    candidates.setdefault(name,[]).append(row)
    med={k:statistics.median(r["estimate"] for r in rows) for k,rows in candidates.items()}
    fastest=min(med,key=med.get)
    def span(k):
        xs=[r["estimate"] for r in candidates[k]]
        return min(xs),max(xs)
    tied=[k for k in med if span(k)[0]<=span(fastest)[1] and med[k]<=med[fastest]*1.05]
    pick=min(tied,key=lambda k:(int(k.split("-")[1]), med[k]))
    weights={}
    for j in candidates[pick]:
        for val in j["values"]:
            n,_,_,mode,a=val["key"]
            weights.setdefault(f"{n}-{mode}-{a}",[]).append(
                val["train"]*train_factor+(val["score"]+val["receipt"])*score_factor)
    choice=dict(signature=sig,kind=pick.split("-")[0],count=int(pick.split("-")[1]),
                median_seconds=med[pick], weight={k:statistics.median(v) for k,v in weights.items()},
                all_medians=med,all_ranges={k:list(span(k)) for k in med})
    report["selection"]=choice
    app.io.publish(folder/"timing.json",report)
    app.io.publish(folder/"selection.json",choice)
    print(json.dumps(choice,indent=2))


def prepare(app, action, sig):
    folder=app.ROOT/"timing"/sig[:16]
    folder.mkdir(parents=True,exist_ok=True)
    with app.exclusive(folder):
        if action=="check":
            result=validate(app,dict(app.SPEC,seed=app.SPEC["check_seed"]),sig,folder)
            app.io.publish(folder/"checks.json",result)
            print(result)
        else:
            if app.io.read(folder/"checks.json")["signature"] != sig:
                raise ValueError("Run checks before timing")
            if (folder/"selection.json").exists():
                print(app.io.read(folder/"selection.json"))
                return
            bench(app,sig,dict(app.SPEC,seed=app.SPEC["timing_seed"]),folder)
