"""Compare free ensembles, ablate drift normalization, and diagnose conditional readout."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import hashlib
import os
from pathlib import Path
import time

for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[key]="1"

import numpy as np
import torch
from filelock import FileLock
from threadpoolctl import threadpool_limits
from benchmark import ROOT, measure_peak, save
from conditional_analysis import coefficients, forecasts, load, summarize
from conditional_trial import (attraction_weights,diagnostic_batches,evaluate,independent_records,objective,probes,
                               source,test_conditions)
from guarded_ar import TEMPERATURES
from mechanism_benchmark import SOURCE_FILES, cell_name, digest, write_once
from scale_study import attraction, pauli_actions
from unravel_console import Progress
from unravel_fit import Circuit, measured_bank, rng
from unravel_source import SIZES, conditions, product_kets, readout


ARCHIVE=ROOT/"results"/"mechanism-full-d1bc8bf7b6"
FAMILIES=("ising","xxz","brick","xy","facilitated")
ARMS={256:("ar","mmd","born"),1024:("ar","mmd","born","row","row_match","mmd_match")}
FILES=(*SOURCE_FILES,"unravel_console.py","conditional_trial.py","conditional_analysis.py","conditional_benchmark.py",
       "conditional_protocol.md")


def stops(pilot):
    return (2,6,12,20) if pilot else (64,512,1024,2048)


def jobs_for(pilot):
    if pilot:
        return [(n,f,31001) for n,f in zip(SIZES,("ising","xxz","xy","facilitated"))]
    return [(n,f,s) for s in range(31101,31109) for f in FAMILIES for n in (10,4,8,6)]


def contexts(seed,pilot):
    return [(i,c) for i,c in enumerate(conditions(seed,"train"))
            if not pilot or (c.instance==0 and c.time==9)]


def notify(folder,root,label,current,total):
    if (root/"stop.request").exists():
        raise InterruptedError("Completed checkpoints saved")
    try:
        save(folder/"status.json",dict(label=label,current=current,total=total))
    except PermissionError:
        pass


def raw_data(folder,n,f,s,cs,progress):
    path=folder/"train.npz"
    if path.exists():
        with np.load(path) as z:
            return [tuple(z[f"{key}{i}"] for key in "hao") for i,_ in cs]
    result=[]; arrays={}
    for j,(i,c) in enumerate(cs):
        progress("training records",j,len(cs))
        gen=rng(s,3510,i)
        chunks=[]
        for _ in range(8):
            x,h=source(n,f,s,c,128,gen)
            a,o=readout(x,n,gen)
            chunks.append((h,a,o))
        item=tuple(np.concatenate(parts) for parts in zip(*chunks))
        arrays.update({f"{key}{i}":v for key,v in zip("hao",item)})
        result.append(item)
    tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as fp:
        np.savez_compressed(fp,**arrays)
    tmp.replace(path)
    return result


def atomic_torch(path,obj):
    tmp=path.with_suffix(".tmp")
    torch.save(obj,tmp)
    tmp.replace(path)


def selfcheck():
    torch.manual_seed(304)
    x=torch.randn(16,16,dtype=torch.complex64)
    x=(x/x.norm(dim=1,keepdim=True)).requires_grad_()
    y=x.detach().roll(2,0)
    actions=pauli_actions(4)
    base=attraction(x,y,actions,TEMPERATURES)
    copy=attraction_weights(x,y,actions,False)[0]
    torch.testing.assert_close(base,copy)
    torch.testing.assert_close(torch.autograd.grad(base,x)[0],torch.autograd.grad(copy,x)[0])
    c=test_conditions(31000,True)[1]
    ref=independent_records(4,"facilitated",31000,[c],16)[0]
    for perm in ref["perms"]:
        np.testing.assert_array_equal(np.sort(perm),np.arange(16))
        assert np.all(perm!=np.arange(16))
    np.testing.assert_allclose(np.linalg.norm(ref["truth"],axis=1),1,atol=2e-6)
    # Check the local Pauli readout convention for X, Y and Z eigenstates.
    for axis in range(3):
        ket=product_kets(np.array([[axis]],np.int8),np.array([1],np.int16))
        gen=rng(31000,axis)
        a,o=readout(np.repeat(ket,128,axis=0),1,gen)
        assert np.all(o[a[:,0]==axis]==1)


def fit(folder,n,s,b,arm,cs,data,bank,eval_cs,refs,batches,pilot,progress):
    ticks=stops(pilot)
    end=ticks[1] if b==256 else ticks[-1]
    path=folder/f"fit-{b}-{arm}.json"
    statefile=folder/f"state-{b}-{arm}.pt"
    if path.exists():
        return
    torch.manual_seed(s+974)
    model=Circuit(n,6)
    pars=list(model.parameters())
    opt=torch.optim.Adam(pars,lr=.003)
    stream=rng(s,975); pos=rng(s,976)
    curves={}; norms=[]; seconds=0.; maxerr=0.; start=0
    if statefile.exists():
        ck=torch.load(statefile,map_location="cpu",weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["adam"])
        stream.bit_generator.state=ck["stream"]; pos.bit_generator.state=ck["pos"]
        curves,norms,seconds,maxerr,start=(ck[k] for k in ("curves","norms","seconds","maxerr","step"))
    reference=load(folder/f"fit-{b}-ar.json")["displacement"] if arm.endswith("_match") else None
    actions=pauli_actions(n)
    def score(step):
        progress(f"{b} {arm} scoring",step,end)
        curves[str(step)]=dict(rows=evaluate(model,n,s,eval_cs,refs,bank),
            probes=probes(model,batches,actions) if step in (0,ticks[0],ticks[1]) else [],
            seconds=seconds,mean_norm=float(np.mean(norms)) if norms else 0.,match_error=maxerr)
    if not curves:
        score(0)
    for step in range(start+1,end+1):
        if step%32==1:
            progress(f"{b} {arm} training",step-1,end)
        before=time.perf_counter()
        j=stream.integers(len(cs))
        d=data[j]
        ix=stream.integers(len(d["hist"]),size=16)
        x=model(cs[j],d["hist"][ix])
        if arm=="born":
            y=torch.from_numpy(product_kets(d["axes"][ix],d["outcome"][ix]))
        else:
            iy=pos.integers(len(d["hist"]),size=len(ix))
            y=d["states"][d["inverse"][iy]]
        loss=objective(arm,x,y,actions)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pars,5.,error_if_nonfinite=True)
        previous=[p.detach().clone() for p in pars]
        opt.step()
        with torch.no_grad():
            delta=[p-v for p,v in zip(pars,previous)]
            norm=torch.cat([v.reshape(-1) for v in delta]).norm().item()
            if reference is not None:
                required=reference[step-1]
                if norm<=0 and required>0:
                    raise FloatingPointError("Cannot match a positive step with a zero update")
                for p,old,dx in zip(pars,previous,delta):
                    p.copy_(old+dx*(required/max(norm,1e-30)))
                norm=torch.cat([(p-v).reshape(-1) for p,v in zip(pars,previous)]).norm().item()
                maxerr=max(maxerr,abs(norm-required)/max(required,1e-12))
                if maxerr>5e-4:
                    raise FloatingPointError("Applied Adam step differs from the reference")
        norms.append(norm)
        seconds+=time.perf_counter()-before
        if step in ticks:
            score(step)
            snapshot=dict(step=step,model=model.state_dict(),adam=opt.state_dict(),stream=stream.bit_generator.state,
                          pos=pos.bit_generator.state,curves=curves,norms=norms,seconds=seconds,maxerr=maxerr)
            if step==ticks[1] and step!=end:
                atomic_torch(folder/f"weights-{b}-{arm}-mid.pt",dict(model.named_parameters()))
            atomic_torch(statefile,snapshot)
    out=dict(budget=b,arm=arm,curves=curves,peak_mib=measure_peak())
    if arm=="ar":
        out["displacement"]=norms
    save(path,out)


def group(root,stage,job,pilot):
    n,f,s=job
    folder=root/cell_name(*job)
    folder.mkdir(exist_ok=True)
    start=time.perf_counter()
    def progress(label,step,total):
        notify(folder,root,label,step,total)
    with threadpool_limits(limits=1):
        torch.set_num_threads(1)
        indexed=contexts(s,pilot)
        cs=[c for _,c in indexed]
        eval_cs=test_conditions(s,pilot)
        assert not {(c.u,c.v) for c in cs}&{(c.u,c.v) for c in eval_cs}
        raw=raw_data(folder,n,f,s,indexed,progress)
        if stage=="blind":
            write_once(folder/"forecast.json",forecasts(n,cs,eval_cs,raw,load(root/"predictor.json")))
        else:
            progress("independent readouts",0,1)
            refs=independent_records(n,f,s,eval_cs,24 if pilot else 192)
            for b,arms in ARMS.items():
                if all((folder/f"fit-{b}-{a}.json").exists() for a in arms):
                    continue
                progress("reconstructing training states",b,1024)
                data,bank=measured_bank(n,cs,raw,b)
                batches=diagnostic_batches(n,f,s,cs,data)
                for a in arms:
                    fit(folder,n,s,b,a,cs,data,bank,eval_cs,refs,batches,pilot,progress)
        save(folder/(stage+".json"),dict(seconds=time.perf_counter()-start,peak_mib=measure_peak(),
             raw_hash=digest(folder/"train.npz"),forecast_hash=digest(folder/"forecast.json")))


def stage_run(root,stage,jobs,pilot,workers,pool):
    pending=[j for j in jobs if not (root/cell_name(*j)/(stage+".json")).exists()]
    progress=Progress(len(jobs)-len(pending),len(jobs))
    active={}
    jobs_left=iter(pending)
    try:
        while True:
            while len(active)<workers:
                j=next(jobs_left,None)
                if j is None:
                    break
                active[pool.submit(group,root,stage,j,pilot)]=j
            if not active:
                break
            done,_=wait(active,timeout=.8,return_when=FIRST_COMPLETED)
            for fut in done:
                fut.result()
                del active[fut]
                progress.done+=1
            labels=[]
            for j in active.values():
                folder=root/cell_name(*j)
                try:
                    state=load(folder/"status.json")
                    completed=len(list(folder.glob("fit-*.json")))
                    labels.append(f"{j[0]}q {completed}/9 {state['label']} {state['current']}/{state['total']}")
                except (OSError,ValueError):
                    labels.append(f"{j[0]}q starting")
            progress.show(stage+" "+" | ".join(labels))
        progress.show(stage+" complete",final=True)
    except BaseException:
        (root/"stop.request").touch()
        progress.show(stage+" stopped",final=True)
        raise


def run(pilot,workers):
    files=[ARCHIVE/"contrasts.csv",*sorted((ARCHIVE/"confirm").glob("*/inputs-*.json"))]
    if len(files)!=257:
        raise ValueError("The completed prior run and its 256 record-feature files are required")
    key=hashlib.sha256("".join(digest(p) for p in [*(ROOT/f for f in FILES),*files]).encode()).hexdigest()[:10]
    root=ROOT/"results"/f"conditional-{'pilot' if pilot else 'full'}-{key}"
    root.mkdir(exist_ok=True,parents=True)
    jobs=jobs_for(pilot)
    with FileLock(str(root/"active.lock"),timeout=0):
        print(root,flush=True)
        start=time.perf_counter()
        (root/"stop.request").unlink(missing_ok=True)
        selfcheck()
        write_once(root/"protocol.json",dict(signature=key,jobs=[list(j) for j in jobs],steps=list(stops(pilot)),
              arms={str(k):list(v) for k,v in ARMS.items()},design=(ROOT/"conditional_protocol.md").read_text(encoding="utf8")))
        if not (root/"predictor.json").exists():
            save(root/"predictor.json",coefficients(ARCHIVE))
        already=sum((root/cell_name(*j)/"confirm.json").exists() for j in jobs)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            stage_run(root,"blind",jobs,pilot,workers,pool)
            for j in jobs:
                folder=root/cell_name(*j); manifest=load(folder/"blind.json")
                if any(digest(folder/name)!=manifest[key] for name,key in
                       [("train.npz","raw_hash"),("forecast.json","forecast_hash")]):
                    raise ValueError(f"Training data or blind forecasts changed: {folder}")
            stage_run(root,"confirm",jobs,pilot,workers,pool)
        summarize(root,jobs,pilot,stops(pilot))
        if already<len(jobs):
            save(root/"timing.json",dict(wall=time.perf_counter()-start,workers=workers,
                previously_complete=already,groups=len(jobs)))
        print(root/"report.md",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--calibrate",action="store_true")
    parser.add_argument("--workers",type=int,choices=range(1,9),default=3)
    args=parser.parse_args()
    run(args.calibrate,args.workers)
