"""NATIVE-027 frozen-field diagnostic. Never advances the archived optimizer."""
import argparse
import multiprocessing as mp
from pathlib import Path
import sys
import time

import qdm_scaling as base
import numpy as np
from scale_chain import Meter, models, rng_for, distance, paired, screened_gradient
from curve_progress import Progress

io=base.io
SPEC=io.read(io.ROOT/"research/protocols/NATIVE-027.json")
ROOT=io.ROOT/"runs"/SPEC["card"]
SRC=io.ROOT/SPEC["source"]
OLD=io.read(SRC/"manifest.json")
if (io.digest(io.canonical(OLD))!=SPEC["signature"] or io.read(SRC/"status.json")["stage"]!="verified"
        or OLD["spec"]["seed"]!=260333):
    raise ValueError("Mismatched frozen model source")
for name in SPEC["files"]:
    if name.startswith("experiments/") and io.digest((io.ROOT/name).read_bytes())!=OLD["files"][name]:
        raise ValueError("Frozen training code changed")


def source(n,i):
    obj=io.read(base.receipt(SRC,(n,i,"qdm")))
    b=obj["body"]
    if (b["signature"]!=SPEC["signature"] or b["key"]!=[n,i,"qdm"] or
            obj["sha256"]!=io.digest(io.canonical(b))):
        raise ValueError("Invalid source receipt")
    path=b["state"]["path"]
    if [p["cap"] for p in path]!=OLD["spec"]["budgets"]:
        raise ValueError("Incomplete training path")
    return obj["sha256"],[np.array(x["weights"]) for x in path if x["cap"] in SPEC["caps"]]


def scenario(n,i,mode):
    root=SPEC[mode]
    seed=(root,n,i)
    p,q=models((OLD["spec"]["seed"],n,i) if mode=="seed" else seed,n)
    if mode=="seed":
        _,ws=source(n,i)
    else:
        ws=[q.weights.copy(),rng_for(*seed,85).normal(0,.7,q.weights.shape)]
    return seed,p,q,ws


def panels(n,i,mode,backend):
    seed,p,q,ws=scenario(n,i,mode)
    unit=OLD["spec"]["units"][str(n)]
    result=[[],[]]
    for j in range(2):
        size=SPEC["panel"]
        a=p.draw(rng_for(*seed,10,j),size)
        x=q.design(rng_for(*seed,11,j),size)
        if backend=="cpu":
            aa=1-distance(a,a,n,True)
        else:
            import torch
            from fair_cuda import within
            def tri(arr):
                return float(within(torch,torch.as_tensor(arr,dtype=torch.float64,device="cuda"),n).item())
            aa=1-tri(a)
        for k,w in enumerate(ws):
            b=x@w
            if backend=="cpu":
                bb=1-distance(b,b,n,True)
                ab=1-distance(a,b,n,False)
            else:
                bb=1-tri(b)
                # Unordered pairs in the union = two triangles + the cross rectangle.
                ab=((1-tri(np.vstack([a,b])))*(2*size-1)-(aa+bb)*(size-1)/2)/size
            d=aa+bb-2*ab
            result[k].append(dict(A=aa,B=bb,C=ab,T=d/unit,R=d/(aa+bb)))
    return result


def shifts(angles,col):
    delta=np.zeros(angles.shape[1])
    delta[col]=np.pi/2
    return angles+delta,angles-delta


def finite(meter,x,col,screen):
    a=x@meter._student.weights
    ab=shifts(a,col)
    sides=[screened_gradient(meter,k,a,ab,4,False,screen) for k in (0,1)]
    return np.array([x.T@v/len(x) for v in sides])


def reference(x,q,source,n,col):
    # Separate independent banks for every query, side and half.
    a=np.repeat(x@q.weights,len(source)//len(x),axis=0)
    fh,fl=[paired(t,source,n).reshape(len(x),-1) for t in shifts(a,col)]
    w=np.exp(2*(paired(a,source,n).reshape(len(x),-1)-1))
    return x.T@((w*(fh-fl)).sum(axis=1)/w.sum(axis=1))/len(x)


def score_derivatives(q,fixed,n,col,unit):
    teacher,x,y=fixed
    a,b=x@q.weights,y@q.weights
    def der(t,u,z):
        # d(1-sqrt(1-F))/dw on the first argument of F.
        f=paired(t,u,n)
        if np.max(f)>=1:
            raise ValueError("Nondifferentiable evaluation pair")
        hi,lo=shifts(t,col)
        return z.T@((paired(hi,u,n)-paired(lo,u,n))/(4*np.sqrt(1-f)))/len(t)
    dc=der(a,teacher,x)
    db=der(a,b,x)+der(b,a,y)
    return np.stack([dc,(2*dc-db)/unit])


def triple(seed,p,q,m):
    return (p.draw(rng_for(*seed,12),m),q.design(rng_for(*seed,13),m),q.design(rng_for(*seed,14),m))


def task(key):
    n,i,mode,backend=key
    seed,p,q,ws=scenario(n,i,mode)
    cols=rng_for(*seed,17).choice(6*n-2,SPEC["blocks"],replace=False)
    hold=triple(seed,p,q,SPEC["triples"])
    unit=OLD["spec"]["units"][str(n)]
    out=[]
    scores=panels(n,i,mode,"cpu") if backend=="cpu" else [None,None]
    for k,w in enumerate(ws):
        q.weights=w
        meter=Meter(p,q,(*seed,20,k),SPEC["budget"])
        screen=rng_for(*seed,21,k)
        blocks=[]
        for j,col in enumerate(cols):
            x=q.design(rng_for(*seed,24,j),SPEC["queries"])
            v=np.stack([finite(meter,x,col,screen) for _ in range(SPEC["repeats"])])
            ref=np.array([[reference(x,q,f.draw(rng_for(*seed,25,j,h,r),len(x)*SPEC["bank"]),n,col)
                           for r,f in enumerate((p,q))] for h in range(2)])
            deriv=score_derivatives(q,hold,n,col,unit)
            blocks.append(dict(col=int(col),finite=v.tolist(),ref=ref.tolist(),deriv=deriv.tolist()))
        out.append(dict(bill=meter.bill(),shifts=meter.shifts,blocks=blocks,panels=scores[k]))
    return (n,i),out


def audit(key,out):
    n,i=key
    if len(out)!=2:
        raise ValueError("Missing snapshot")
    for s in out:
        b=s["bill"]
        base.check_bill(b,n)
        if (b["inverse"]>SPEC["budget"] or sum(b["handles"])-b["rejected"]!=64*64
                or any(d!=64*256 or not 0<=u<=d for u,d in s["shifts"])
                or len(s["panels"])!=2 or len(set(x["col"] for x in s["blocks"]))!=8):
            raise ValueError("Readout or block count mismatch")
        for p in s["panels"]:
            d=p["A"]+p["B"]-2*p["C"]
            if (p["T"]!=d/OLD["spec"]["units"][str(n)] or p["R"]!=d/(p["A"]+p["B"])
                    or min(p["A"],p["B"],p["C"])<0):
                raise ValueError("Score mismatch")
        for label,expected in [("finite",(8,8,2,4)),("ref",(8,2,2,4)),("deriv",(8,2,4))]:
            v=np.array([x[label] for x in s["blocks"]])
            if v.shape!=expected or not np.isfinite(v).all():
                raise ValueError("Field shape")
    if [v["col"] for v in out[0]["blocks"]]!=[v["col"] for v in out[1]["blocks"]]:
        raise ValueError("Unpaired snapshots")


def path(folder,key):
    return folder/("n%02d-t%03d.json"%key)


def save(folder,sig,key,out):
    audit(key,out)
    b=dict(signature=sig,key=list(key),snapshots=out)
    io.publish(path(folder,key),dict(body=b,sha256=io.digest(io.canonical(b))))


def load(folder,sig,key):
    obj=io.read(path(folder,key))
    b=obj["body"]
    if b["key"]!=list(key) or b["signature"]!=sig or io.digest(io.canonical(b))!=obj["sha256"]:
        raise ValueError("Invalid receipt")
    audit(key,b["snapshots"])
    return b["snapshots"]


def batch(pool,folder,sig,keys,mode,backend,label,bar=None):
    if bar is None:
        cached=[k for k in keys if path(folder,k).exists()]
        for key in cached:
            load(folder,sig,key)
        with Progress(label,len(keys),len(cached)) as active:
            return batch(pool,folder,sig,[k for k in keys if k not in cached],mode,backend,label,active)
    if not keys:
        return
    jobs=pool.imap_unordered(task,[(*k,mode,backend) for k in keys])
    left=len(keys)
    while left:
        try:
            key,out=jobs.next(.35)
        except mp.TimeoutError:
            bar.show()
            continue
        if backend=="cuda":
            for row,v in zip(out,panels(*key,mode,backend)):
                row["panels"]=v
        save(folder,sig,key,out)
        bar.advance()
        left-=1


def run(info,workers,backend,verify):
    import field_analysis
    sig=io.digest(io.canonical(info))
    folder=ROOT/sig[:16]
    if not verify:
        folder.mkdir(exist_ok=True,parents=True)
    base.publish(folder,"manifest.json",info,verify)
    keys=[(n,i) for i in range(24) for n in reversed(SPEC["sizes"])]
    if not verify:
        state=folder/"status.json"
        start=time.perf_counter()
        prior=io.read(state)["elapsed"] if state.exists() else 0
        def mark(stage):
            base.atomic(state,io.canonical(dict(stage=stage,workers=workers,signature=sig,
                         elapsed=prior+time.perf_counter()-start)))
        mark("running")
        try:
            with mp.get_context("spawn").Pool(workers,initializer=base.init_worker) as pool:
                batch(pool,folder,sig,keys,"seed",backend,"Frozen QDM")
            mark("analysis")
            rows={k:load(folder,sig,k) for k in keys}
            base.publish(folder,"summary.json",field_analysis.summarize(rows,SPEC,OLD["spec"]["units"]),False)
            run(info,workers,backend,True)
            mark("verified")
        except BaseException as exc:
            mark("interrupted" if isinstance(exc,KeyboardInterrupt) else "failed")
            raise
    else:
        with Progress("Verify",len(keys)+1) as bar:
            rows={}
            for key in keys:
                rows[key]=load(folder,sig,key)
                bar.advance()
            result=field_analysis.summarize(rows,SPEC,OLD["spec"]["units"])
            base.publish(folder,"summary.json",result,True)
            bar.advance()
        print(result["decision"],folder,flush=True)


def main():
    import field_check
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("check","bench","run","verify"))
    args=parser.parse_args()
    info=base.manifest(SPEC)
    tag=io.digest(io.canonical(info))[:16]
    dest=ROOT/"timing"
    dest.mkdir(exist_ok=True,parents=True)
    print("NATIVE-027",args.action,tag,flush=True)
    if args.action in ("check","bench"):
        field_check.execute(sys.modules[__name__],args.action,dest,tag)
        return
    opts=io.read(dest/f"selection-{tag}.json")["selection"]
    info["config"]=opts
    info["parents"]={f"{n}-{i}":source(n,i)[0] for n in SPEC["sizes"] for i in range(24)}
    run(info,opts["workers"],opts["backend"],args.action=="verify")


if __name__=="__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Interrupted. Repeat the same command to resume.")
