"""Nonproduction checks and timing for NATIVE-026."""
import multiprocessing as mp
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np

from t_scaling_pilot import cross_check, advance
import scaling_analysis as stats
from curve_progress import Progress


def known_laws(spec):
    """Exercise the complete grid and decision rules without drawing formal teachers."""
    from scipy.special import ndtri
    expected={"power":"moderate-power","exp":"exponential-favored","missing":"inconclusive"}
    answers={}
    for kind,decision in expected.items():
        rows=[]
        for n in spec["fit"]+spec["predict"]:
            loc=18+1.4*np.log2(n/2) if kind!="exp" else 18+.52*(n-2)
            if kind=="missing" and n>6:
                loc=29
            for i in range(spec["teachers"]):
                when=2**(loc+.42*ndtri((i+.5)/spec["teachers"]))
                scores=[[.06,.08] if cap>=when else [.22,.25] for cap in spec["budgets"]]
                rows.append(dict(n=n,qdm=dict(scores=scores),diag=dict(
                    initial=[1.,1.],oracle=[0.,0.],sweep=dict(inverse=900*(6*n-2)))))
        lock=stats.freeze(spec,[r for r in rows if r["n"] in spec["fit"]])
        result=stats.compare(spec,rows,lock)
        if result["decision"]!=decision or (kind=="missing" and "unobserved-median" not in result["flags"]):
            raise ValueError(f"Bad decision for synthetic {kind}")
        answers[kind]=result["decision"]
    return answers


def check(run,info,folder):
    error=cross_check()
    # Confirmation at the second positive checkpoint, even if later lost.
    fake=[dict(scores=[[.01,.01],[.1,.1],[.15,.6],[.4,.4]],steps=[1,2,3,4]),
          dict(scores=[[.02,.3],[.03,.03],[.11,.07],[.08,.09]],steps=[1,2,3,4])]
    trial=run.report.outcome(dict(budgets=[10,20,30,40]),fake,.1)
    if trial["count"]!=1 or trial["median"]!=20 or trial["retained"] or trial["steps_at_hit_or_cap"]!=3:
        raise ValueError("Hit, relapse or cap handling")
    if run.report.outcome(dict(budgets=[10,20,30,40]),fake[1:],.1)["median"] is not None:
        raise ValueError("Right censoring")
    spec=info["spec"]
    s=dict(spec,fit=[2,3],predict=[4],teachers=1,seed=spec["check_seed"],panel=20,
           budgets=[8192,16384,32768,65536],bootstrap=8)
    test=dict(info,spec=s)
    sig=run.io.digest(run.io.canonical(test))
    with TemporaryDirectory(dir=folder,prefix="check-") as tmp:
        root=Path(tmp)
        # Budget 8192 interrupts both methods mid-update. Deliberately split there.
        for rule in ("qdm","ot"):
            key=2,0,rule
            run.task((root,sig,s,key),stop_after=1)
            initial=run.load(root,sig,s,key)
            if len(initial["path"])!=1 or initial["executed"]["inverse"]!=8192:
                raise ValueError("Prefix not persisted")
        got=run.execute(root,test,2)
        if (got["training"]["inverse"]!=6*65536 or
                "unobserved-median" not in got["comparison"]["flags"]):
            raise ValueError("Missing cap accounting")
        for rule in ("qdm","ot"):
            state=run.load(root,sig,s,(2,0,rule))
            uninterrupted=advance(s,(s["seed"],2,0),2,rule,65536)
            if any(state[k]!=v for k,v in uninterrupted.items()):
                raise ValueError("Checkpoint changes the trajectory")
        old={p:p.stat().st_mtime_ns for p in root.glob("n*.json")}
        if got!=run.execute(root,test,2) or any(p.stat().st_mtime_ns!=d for p,d in old.items()):
            raise ValueError("Finished runs not reused")
        if got!=run.execute(root,test,2,True):
            raise ValueError("Summary mismatch")
        # Force a crossed trajectory in a separate throwaway folder to check full paths.
        other=root/"early"
        other.mkdir()
        fast=dict(s,epsilon=100.)
        k=(3,1,"qdm")
        run.task((other,sig,fast,k))
        path=run.load(other,sig,fast,k)["path"]
        if len(path)!=4 or path[-1]["cap"]!=65536:
            raise ValueError("Unwanted early stopping")
        file=run.base.receipt(root,(2,0,"qdm"))
        data=run.io.read(file)
        data["body"]["state"]["path"][0]["panels"][0]["T"]+=1
        run.base.atomic(file,run.io.canonical(data))
        try:
            run.load(root,sig,s,(2,0,"qdm"))
        except ValueError:
            pass
        else:
            raise ValueError("Damaged score accepted")
        try:
            run.audit(s,(2,0,"qdm"),data["body"]["state"])
        except ValueError:
            pass
        else:
            raise ValueError("Invalid score identity")
        return dict(synthetic=known_laws(spec),max_panel_error=error,continued=True,corruption_rejected=True,
                    all_caps_after_hit=True,censoring=True,checked_reads=got["training"]["inverse"],
                    diagnostic=got["diagnostic"]["inverse"])


def prime(i):
    import os
    from scale_chain import distance,paired
    a=np.zeros((2,10))
    paired(a,a,2)
    distance(a,a,2,True)
    time.sleep(.1)
    return os.getpid()


def bench(run,info,folder,workers):
    spec=info["spec"]
    sig=run.io.digest(run.io.canonical(info))
    s=dict(spec,teachers=2,seed=spec["bench_seed"],budgets=[32768,262144,1048576])
    sizes=s["fit"]+s["predict"]
    with TemporaryDirectory(dir=folder,prefix="bench-") as tmp:
        root=Path(tmp)
        ctx=mp.get_context("spawn")
        queue=ctx.Queue()
        start=time.perf_counter()
        with ctx.Pool(workers,initializer=run.init,initargs=(queue,)) as pool:
            with Progress("Warmup",workers*5) as bar:
                seen=set()
                for pid in pool.imap_unordered(prime,range(workers*5)):
                    seen.add(pid)
                    bar.advance()
            tick=time.perf_counter()
            times=run.stage(pool,queue,root,sig,s,sizes,"Timing T")
            wall=time.perf_counter()-tick
        rows=run.collect(root,sig,s,sizes)
        if len(rows)!=len(sizes)*s["teachers"]:
            raise ValueError("Incomplete timing")
        used=sum(x["elapsed"] for x in times)
        concurrency=used/wall
        factor=spec["teachers"]/s["teachers"]
        by_arm={}
        for rule in ("qdm","ot"):
            subset=[x for x in times if x["key"][2]==rule]
            train=sum(x["train"]*spec["budgets"][-1]/x["reads"] for x in subset)
            score=sum(x["score"]*len(spec["budgets"])/x["count"] for x in subset)
            setup=sum(x["setup"] for x in subset)
            by_arm[rule]=dict(train=round(factor*train/concurrency,1),
                              score_and_save=round(factor*score/concurrency,1),
                              panel_and_controls=round(factor*setup/concurrency,1))
        seconds=tick-start+sum(sum(v.values()) for v in by_arm.values())
        return dict(workers=workers,active_workers=len(seen),startup=tick-start,wall=wall,
                    reads=sum(x["reads"] for x in times),
                    diagnostics=sum(x["diag"]["sweep"]["inverse"] for x in rows),
                    concurrency=concurrency,estimate=seconds,projected_seconds=by_arm,
                    estimated_receipt_bytes=int(factor*sum(p.stat().st_size for p in root.glob("n*.json"))
                                                *len(spec["budgets"])/len(s["budgets"])),tasks=times)


def perform(run,folder,info,action,workers):
    sig=run.io.digest(run.io.canonical(info))
    result=check(run,info,folder) if action=="check" else bench(run,info,folder,workers)
    path=folder/f"{action}-{sig[:16]}-{time.time_ns()}.json"
    run.io.publish(path,dict(signature=sig,**result))
    print(path)
    print({k:v for k,v in result.items() if k!="tasks"})
