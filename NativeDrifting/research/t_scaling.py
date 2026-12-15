"""NATIVE-026. Cumulative trajectories scored with frozen NATIVE-025 calibration."""
import argparse
from contextlib import contextmanager
import multiprocessing as mp
import os
from pathlib import Path
from queue import Empty
import sys
import time

import qdm_scaling as base  # also pins BLAS threads and registers the experiment path
import numpy as np
import scaling_analysis as stats
from scale_chain import advance, models, teacher_weights
from t_scaling_pilot import Panels, calibration, REF, DIGEST
from curve_progress import Progress
import t_scaling_report as report

io = base.io
SPEC = io.read(io.ROOT/"research/protocols/NATIVE-026.json")
ROOT = io.ROOT/"runs"/SPEC["card"]


def inputs(spec):
    if spec["calibration"] != REF or spec["calibration_sha256"] != DIGEST:
        raise ValueError("Unexpected calibration")
    ref=calibration()
    src=io.project_file(spec["evidence"])
    if io.digest(src.read_bytes())!=spec["evidence_sha256"]:
        raise ValueError("NATIVE-025 evidence changed")
    evidence=io.read(src)
    if evidence["failed"]["T"] or sorted(ref)!=spec["fit"]+spec["predict"]:
        raise ValueError("Unsupported calibration")
    for n,b in ref.items():
        if b!=evidence["calibration"][str(n)]["baseline"] or not b>0:
            raise ValueError("Mismatched scale")
    return base.manifest(dict(spec,units={str(n):v for n,v in ref.items()}))


def check_scores(scores,unit):
    if len(scores)!=2:
        raise ValueError("Two panels required")
    for p in scores:
        a,b,c=p["A"],p["B"],p["C"]
        if (not 0 <= min(a,b,c) <= max(a,b,c) <= 1 or a+b<=0 or
                p["T"]!=(a+b-2*c)/unit or p["R"]!=(a+b-2*c)/(a+b)):
            raise ValueError("Inconsistent calibrated score")


def controls(spec, seed, n, panel):
    p,q=models(seed,n)
    wrong=teacher_weights((*seed,92),n)
    sweep=advance(spec,seed,n,"qdm",spec["diagnostic_limit"],one_sweep=True,diagnostic=True)
    if sweep["updates"]!=6*n-2:
        raise ValueError("Independent sweep exceeds diagnostic cap")
    return dict(initial=panel.score(q.weights),oracle=panel.score(p.weights),
                wrong=panel.score(wrong),sweep=sweep["paid"])


def check_batch(b,n,steps,rule):
    base.check_bill(b,n)
    if rule=="qdm":
        if sum(b["handles"])-b["rejected"]!=64*steps or min(b["teacher"],b["student"])<256*steps:
            raise ValueError("Incorrect QDM accounting")
    elif b["inverse"]!=192*steps or b["student"] or b["handles"]!=[4*steps,0]:
        raise ValueError("Incorrect OT accounting")


def audit(spec,key,state):
    n,t,rule=key
    unit=spec["units"][str(n)]
    m=6*n-2
    points=state["path"]
    if not 1<=len(points)<=len(spec["budgets"]):
        raise ValueError("Invalid checkpoint count")
    if rule=="qdm":
        d=state["diag"]
        check_batch(d["sweep"],n,m,rule)
        if d["sweep"]["inverse"]>spec["diagnostic_limit"]:
            raise ValueError("Sweep budget exceeded")
        for name in ("initial","oracle","wrong"):
            check_scores(d[name],unit)
    prev=None
    for point,cap in zip(points,spec["budgets"]):
        b,e=point["paid"],point["executed"]
        check_batch(b,n,point["updates"],rule)
        base.check_bill(e,n)
        if (point["cap"]!=cap or e["inverse"]!=cap or
                any(b[k]>e[k] for k in ("teacher","student","inverse","max_replay")) or
                np.shape(point["weights"])!=(4,m)):
            raise ValueError("Budget or model mismatch")
        if prev and (prev["updates"]>point["updates"] or
                     any(prev["executed"][k]>e[k] for k in ("teacher","student","inverse","max_replay"))):
            raise ValueError("Regressing path")
        check_scores(point["panels"],unit)
        prev=point
    if (sorted(state["order"])!=list(range(m)) or len(state["rng"])!=6
            or np.shape([state["first"],state["second"]])!=(2,4,m)
            or any(state[k]!=points[-1][k] for k in ("paid","executed","weights","updates"))):
        raise ValueError("Missing or inconsistent continuation state")
    return len(points)


def load(folder,sig,spec,key):
    file=base.receipt(folder,key)
    if not file.is_file():
        return None
    item=io.read(file)
    b=item["body"]
    if b["signature"]!=sig or b["key"]!=list(key) or io.digest(io.canonical(b))!=item["sha256"]:
        raise ValueError(f"Bad receipt {file}")
    audit(spec,key,b["state"])
    return b["state"]


def weight(key,point,spec):
    n,t,rule=key
    caps=spec["budgets"]
    delta=caps[point]-(caps[point-1] if point else 0)
    # Approximate seconds under concurrent CPU load. Only used for progress and scheduling.
    return (.011*n+.02)+(delta/1e6)*((2.35+.095*n) if rule=="qdm" else (.65+.04*n))


EVENTS=None
def init(queue):
    global EVENTS
    base.init_worker()
    EVENTS=queue


def task(job, stop_after=None):
    folder,sig,spec,key=job
    n,i,rule=key
    seed=spec["seed"],n,i
    state=load(folder,sig,spec,key)
    path=state["path"] if state else []
    if len(path)==len(spec["budgets"]):
        return None
    start=time.perf_counter()
    panel=Panels(seed,n,spec["units"][str(n)],spec["panel"])
    diag=(state["diag"] if state else controls(spec,seed,n,panel)) if rule=="qdm" else None
    setup=time.perf_counter()-start
    prior=state["seconds"] if state else 0.
    train,score,reads,count=0.,0.,0,0
    for j in range(len(path),len(spec["budgets"])):
        cap=spec["budgets"][j]
        reads+=cap-(path[-1]["cap"] if path else 0)
        tick=time.perf_counter()
        state=advance(spec,seed,n,rule,cap,state)
        train+=time.perf_counter()-tick
        tick=time.perf_counter()
        v=panel.score(np.asarray(state["weights"]))
        path.append(dict(cap=cap,panels=v,**{k:state[k] for k in ("executed","paid","updates","weights")}))
        state.update(path=path,diag=diag,seconds=prior+time.perf_counter()-start)
        audit(spec,key,state)
        base.save(folder,sig,key,state)
        score+=time.perf_counter()-tick
        count+=1
        if EVENTS is not None:
            EVENTS.put((key,j))
        if stop_after and len(path)==stop_after:
            break
    return dict(key=list(key),count=count,elapsed=time.perf_counter()-start,
                setup=setup,train=train,score=score,reads=reads)


def keys(spec,sizes):
    return [(n,i,r) for n in sizes for i in range(spec["teachers"]) for r in ("qdm","ot")]


def stage(pool,events,folder,sig,spec,sizes,label):
    jobs=keys(spec,sizes)
    todo=[]
    cached=0
    last={}
    for key in jobs:
        s=load(folder,sig,spec,key)
        length=len(s["path"]) if s else 0
        last[key]=length
        cached+=length
        cost=sum(weight(key,k,spec) for k in range(length,len(spec["budgets"])))
        if cost:
            todo.append((cost,key))
    todo.sort(reverse=True)
    times=[]
    total=len(jobs)*len(spec["budgets"])
    with Progress(label,total,cached,sum(c for c,_ in todo)) as bar:
        if not todo:
            return times
        pending=[pool.apply_async(task,((folder,sig,spec,k),)) for _,k in todo]
        empty_polls=0
        while bar.done<total:
            try:
                k,j=events.get(timeout=.35)
                empty_polls=0
                if last[k]!=j:
                    raise ValueError("Out of order worker notification")
                last[k]+=1
                bar.advance(weight=weight(k,j,spec))
            except Empty:
                for job in pending:
                    if job.ready() and not job.successful():
                        job.get()
                if all(job.ready() for job in pending):
                    # Worker notifications may still be in a feeder thread.
                    empty_polls+=1
                    if empty_polls>=8:
                        raise ValueError("Missing progress events")
                bar.show()
        times=[job.get() for job in pending]
    return times


def collect(folder,sig,spec,sizes):
    out=[]
    for n in sizes:
        for i in range(spec["teachers"]):
            r=dict(n=n,t=i)
            for rule in ("qdm","ot"):
                item=load(folder,sig,spec,(n,i,rule))
                if not item or len(item["path"])!=len(spec["budgets"]):
                    raise ValueError(f"Incomplete {rule} {n} {i}")
                if rule=="qdm":
                    d=item["diag"]
                    r["diag"]={k:[p["T"] for p in d[k]] for k in ("initial","oracle","wrong")}
                    r["diag"]["sweep"]=d["sweep"]
                path=item["path"]
                r[rule]=dict(scores=[[p["T"] for p in pt["panels"]] for pt in path],
                             relative=[[p["R"] for p in pt["panels"]] for pt in path],
                             steps=[pt["updates"] for pt in path],bill=item["executed"],
                             tail=item["executed"]["inverse"]-item["paid"]["inverse"])
            out.append(r)
    return out


def analyze(folder,sig,spec,verify):
    with Progress("Verify receipts" if verify else "Build report",5) as bar:
        train=collect(folder,sig,spec,spec["fit"])
        lock=stats.freeze(spec,train)
        base.publish(folder,"prediction-lock.json",lock,True)
        bar.advance()
        rows=train+collect(folder,sig,spec,spec["predict"])
        bar.advance()
        result=report.summarize(spec,rows,lock)
        base.publish(folder,"summary.json",result,verify)
        bar.advance()
        for name,data in report.text_files(spec,result,lock).items():
            if verify:
                if (folder/name).read_bytes()!=data:
                    raise ValueError(f"Bad summary file {name}")
            else:
                base.atomic(folder/name,data)
        bar.advance()
        if verify:
            if io.digest((folder/"scaling.png").read_bytes())!=io.read(folder/"plot.json")["sha256"]:
                raise ValueError("Bad plot digest")
        else:
            data=report.plot(spec,result,lock)
            base.atomic(folder/"scaling.png",data)
            base.atomic(folder/"plot.json",io.canonical(dict(sha256=io.digest(data))))
        bar.advance()
    return result


@contextmanager
def exclusive(folder):
    # OS locks are released even on a forced exit.
    with (folder/"run.lock").open("a+b") as f:
        f.seek(0)
        try:
            if os.name=="nt":
                import msvcrt
                msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(f,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            raise RuntimeError("Already running in this folder") from e
        yield


def execute(folder,info,workers,verify=False):
    spec,sig=info["spec"],io.digest(io.canonical(info))
    if verify:
        base.publish(folder,"manifest.json",info,True)
        return analyze(folder,sig,spec,True)
    folder.mkdir(parents=True,exist_ok=True)
    with exclusive(folder):
        base.publish(folder,"manifest.json",info,False)
        status_path=folder/"status.json"
        tick=time.perf_counter()
        prior=io.read(status_path)["elapsed"] if status_path.exists() else 0.
        def status(stage):
            base.atomic(status_path,io.canonical(dict(stage=stage,signature=sig,workers=workers,
                        elapsed=prior+time.perf_counter()-tick)))
        try:
            status("fit")
            ctx=mp.get_context("spawn")
            queue=ctx.Queue()
            with ctx.Pool(workers,initializer=init,initargs=(queue,)) as pool:
                stage(pool,queue,folder,sig,spec,spec["fit"],"Fit T")
                train=collect(folder,sig,spec,spec["fit"])
                base.publish(folder,"prediction-lock.json",stats.freeze(spec,train),False)
                status("predict")
                stage(pool,queue,folder,sig,spec,spec["predict"],"Test T")
            status("analyze")
            result=analyze(folder,sig,spec,False)
            analyze(folder,sig,spec,True)
            status("verified")
            return result
        except BaseException as exc:
            status("interrupted" if isinstance(exc,KeyboardInterrupt) else "failed")
            raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["check","bench","run","verify"])
    parser.add_argument("--workers",type=int,default=SPEC["workers"])
    args=parser.parse_args()
    if args.workers<=0:
        parser.error("workers must be positive")
    info=inputs(SPEC)
    sig=io.digest(io.canonical(info))
    print(f"{SPEC['card']} {args.action} {sig[:16]} | CPU x{args.workers}",flush=True)
    if args.action in ("check","bench"):
        import t_scaling_checks as checks
        folder=ROOT/"timing"
        folder.mkdir(parents=True,exist_ok=True)
        checks.perform(sys.modules[__name__],folder,info,args.action,args.workers)
    else:
        folder=ROOT/sig[:16]
        result=execute(folder,info,args.workers,args.action=="verify")
        print(result["comparison"]["decision"],folder/"summary.md",flush=True)


if __name__=="__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Interrupted. Use the same command to resume.")
