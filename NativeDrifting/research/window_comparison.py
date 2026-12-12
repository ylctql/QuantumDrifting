"""Continuous-noise teacher-call comparison with capped replay, calibration and resumable receipts."""
import argparse
from importlib.metadata import version
import multiprocessing as mp
import os
import sys
import tempfile
import time

for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"

import numpy as np
from scipy.stats import t

import run as io
sys.path.insert(0,str(io.ROOT/"experiments"))
from window_noise import trial, checkpoints

SPEC="research/protocols/NATIVE-012.json"
CARD="research/cards/NATIVE-012.md"
TIMING=io.ROOT/"research/notes/NATIVE-012-timing.json"


def cells(s):
    return [(k,r) for k in s["K"] for r in s["replays"]]


def key(k,r):
    return f"k{k}-r{r}"


def jobs(s,stage,n,choices=None):
    return [(stage,k,r,i,s,choices[key(k,r)] if choices is not None else None)
            for i in range(n) for k,r in cells(s)]


def job_id(job):
    stage,k,r,i,_,_=job
    return f"{stage}-{key(k,r)}-{i:03d}"


def worker(job):
    stage,k,r,i,s,choices=job
    seed=s["seed_base"][stage]+i
    truth=s["tuning_offsets"][i%len(s["tuning_offsets"])] if stage=="tune" else s["evaluation_offset"]
    if stage.startswith("time"):
        truth=(-1 if i%2 else 1)*0.15
    records,seconds,solver={}, {}, {}
    for method,grid in s["candidates"].items():
        records[method],seconds[method],solver[method]={},{},{}
        for j in (range(len(grid)) if choices is None else [choices[method]]):
            tick=time.perf_counter()
            fit=trial(method,grid[j],k,r,seed,truth,s)
            label=str(j)
            seconds[method][label]=time.perf_counter()-tick
            solver[method][label]=fit.pop("assignment_ns",0)
            records[method][label]=fit
    return job_id(job),records,dict(seconds=seconds,assignment_ns=solver)


def audit(job,data):
    stage,k,r,_,s,choices=job
    if set(data)!=set(s["candidates"]):
        raise ValueError("Missing method")
    limits=checkpoints(s["teacher_cap"])
    for m,rows in data.items():
        indices=range(len(s["candidates"][m])) if choices is None else [choices[m]]
        if set(rows)!={str(i) for i in indices}:
            raise ValueError(f"Wrong configurations for {m}")
        for f in rows.values():
            if m=="dense-ot" and r<k+2:
                if f!={"status":"infeasible","minimum_replay":k+2,"teacher_calls":0}:
                    raise ValueError("Invalid infeasible result")
                continue
            curve=f["curve"]
            if (not 0<f["teacher_calls"]<=s["teacher_cap"] or f["peak_replays"]>r or
                f["teacher_calls"]>r*f["measured_events"] or f["measured_events"]>f["new_events"]
                or not curve or [p["budget"] for p in curve]!=limits[:len(curve)]):
                raise ValueError("Resource or checkpoint audit failed")
            ok=[max(p["error"])<=s["threshold"] for p in curve]
            first=next((p["budget"] for p,v in zip(curve,ok) if v),None)
            hit=next((curve[j]["budget"] for j in range(1,len(ok)) if ok[j] and ok[j-1]),None)
            if first!=f["first_grid"] or hit!=f["confirmed_grid"] or any(p["model_paid"]>p["budget"] for p in curve):
                raise ValueError("Hit or snapshot disagrees with curve")
            if (f["status"]!=("hit" if hit else "censored") or
                curve[-1]["budget"]!=f["teacher_calls"] or f["teacher_calls"]!=(hit or s["teacher_cap"])):
                raise ValueError("Wrong stopping status")


def collect(items,workers,folder=None,signature=None,verify=False,clock=None):
    stage=items[0][0]
    dest=folder/stage if folder is not None else None
    if dest is not None and not verify:
        dest.mkdir(exist_ok=True)
    table={job_id(j):j for j in items}
    rows,perf,todo={},{},[]
    if len(table)!=len(items):
        raise ValueError("Duplicate task")
    start=time.perf_counter()
    last=start
    tty=sys.stderr.isatty()
    initial=0
    predicted=None
    if stage in ("tune","evaluation") and TIMING.is_file():
        timing_data=io.read(TIMING)
        if stage in timing_data.get("projected_minutes",{}):
            predicted=60*timing_data["projected_minutes"][stage]/timing_data["timed_cells"][stage][1]
    def progress(state,final=False,force=False):
        nonlocal last
        now=time.perf_counter()
        if not (final or force) and now-last<(.4 if tty else 30):
            return
        last=now
        done,total=len(rows),len(items)
        elapsed=now-start
        seconds_per_job=predicted
        if done-initial>=min(30,total-initial) and done>initial:
            seconds_per_job=elapsed/(done-initial)
        eta=f"  ETA ~{seconds_per_job*(total-done)/60:.1f} min" if seconds_per_job is not None and done<total else ""
        line=f"{stage} {state}  {done}/{total}  elapsed {elapsed:.1f}s{eta}"
        print(("\r"+line.ljust(86)) if tty else line,file=sys.stderr,flush=True,end="" if tty and not final else "\n")
    def load(path,name):
        saved=io.read(path)
        b=saved["body"]
        if (saved["sha256"]!=io.digest(io.canonical(b)) or b["job"]!=name or b["signature"]!=signature
                or saved["perf_sha256"]!=io.digest(io.canonical(saved["perf"]))):
            raise ValueError(f"Invalid receipt {path}")
        audit(table[name],b["data"])
        return b["data"],saved["perf"]
    pool=None
    try:
        for name,j in table.items():
            path=dest/(name+".json") if dest is not None else None
            if path is not None and (verify or path.exists()):
                rows[name],perf[name]=load(path,name)
            else:
                todo.append(j)
        initial=len(rows)
        progress("verified" if verify else ("cached" if not todo else "running"),not todo,True)
        if todo:
            pool=mp.get_context("spawn").Pool(min(workers,len(todo)))
            stream=pool.imap_unordered(worker,todo,chunksize=1)
            while len(rows)<len(items):
                try:
                    name,data,measures=stream.next(timeout=.4)
                except mp.TimeoutError:
                    progress("running")
                    continue
                if clock is not None and "startup" not in clock:
                    service=sum(sum(a.values()) for a in measures["seconds"].values())
                    clock["startup"]=max(0,time.perf_counter()-start-service)
                audit(table[name],data)
                if dest is not None:
                    path=dest/(name+".json")
                    b=dict(signature=signature,job=name,data=data)
                    receipt=dict(body=b,sha256=io.digest(io.canonical(b)),perf=measures,
                                 perf_sha256=io.digest(io.canonical(measures)))
                    try:
                        io.publish(path,receipt)
                    except ValueError:
                        other,measures=load(path,name)
                        if other!=data:
                            raise ValueError(f"Concurrent runs disagree: {name}")
                rows[name],perf[name]=data,measures
                progress("running")
            pool.close()
            pool.join()
            pool=None
            progress("complete",True)
    except BaseException:
        if pool is not None:
            pool.terminate()
            pool.join()
        progress("interrupted/failed",True)
        raise
    if clock is not None:
        clock["wall"]=time.perf_counter()-start
    return rows,perf


def restricted(f,cap):
    return f["confirmed_grid"] if f["status"]=="hit" else cap


def calibrate(s,items,rows):
    out,choices={},{}
    for k,r in cells(s):
        cell=key(k,r)
        panel=[rows[job_id(j)] for j in items if j[1:3]==(k,r)]
        out[cell],choices[cell]={},{}
        for m,grid in s["candidates"].items():
            stats=[]
            for j in range(len(grid)):
                fits=[v[m][str(j)] for v in panel]
                infeasible=all(f["status"]=="infeasible" for f in fits)
                stats.append(dict(infeasible=infeasible,
                    hits=sum(f["status"]=="hit" for f in fits),
                    restricted_calls=None if infeasible else float(np.mean([restricted(f,s["teacher_cap"]) for f in fits]))))
            available=[j for j,entry in enumerate(stats) if not entry["infeasible"]]
            chosen=min(available,key=lambda j:(stats[j]["restricted_calls"],-stats[j]["hits"],j)) if available else 0
            choices[cell][m]=chosen
            out[cell][m]=stats
    return dict(indices=choices,candidates=s["candidates"],tuning=out)


def summarize(s,items,rows,perf):
    out={}
    for k,r in cells(s):
        part=sorted((j for j in items if j[1:3]==(k,r)),key=lambda j:j[3])
        methods,paired,costs={},{},{}
        for m in s["candidates"]:
            fits=[next(iter(rows[job_id(j)][m].values())) for j in part]
            if all(f["status"]=="infeasible" for f in fits):
                methods[m]=dict(status="infeasible",minimum_replay=k+2)
                continue
            hits=[f for f in fits if f["status"]=="hit"]
            costs[m]=np.array([restricted(f,s["teacher_cap"]) for f in fits])
            observed=sorted(f["confirmed_grid"] for f in hits)
            middle=(len(fits)-1)//2
            methods[m]=dict(n=len(fits),hits=len(hits),censored=len(fits)-len(hits),
                audit_passes_among_hits=sum(f["audit_error"]<=s["threshold"] for f in hits),
                median_confirmed_calls=observed[middle] if middle<len(observed) else None,
                restricted_mean_calls=float(costs[m].mean()),peak_replay=max(f["peak_replays"] for f in fits),
                mean_executed_teacher_calls=float(np.mean([f["teacher_calls"] for f in fits])),
                mean_new_events=float(np.mean([f["new_events"] for f in fits])),
                mean_model_source_calls=float(np.mean([f["model_calls"] for f in fits])),
                mean_assignment_ms=float(np.mean([next(iter(perf[job_id(j)]["assignment_ns"][m].values()))/1e6 for j in part])),
                mean_heldout_ramsey_1_2=np.mean([f["curve"][-1]["ramsey_1_2"] for f in fits],axis=0).tolist())
        for m,x in costs.items():
            if m=="qdm": continue
            gap=costs["qdm"]-x
            half=float(t.isf(.025,len(gap)-1)*gap.std(ddof=1)/np.sqrt(len(gap)))
            paired[m]=dict(mean=float(gap.mean()),descriptive_ci95=[float(gap.mean()-half),float(gap.mean()+half)])
        out[key(k,r)]=dict(methods=methods,qdm_minus_baseline_restricted_calls=paired)
    return out


def timing(s):
    s=dict(s,seed_base=dict(s["seed_base"],time_eval=s["seed_base"]["time"]+1000))
    samples=jobs(s,"time",3)
    clocks={"tune":{},"evaluation":{}}
    with tempfile.TemporaryDirectory(dir=io.ROOT/"runs") as tmp:
        folder=io.ROOT/tmp
        rows,_=collect(samples,s["workers"],folder,"time",clock=clocks["tune"])
        choices=calibrate(s,samples,rows)["indices"]
        fixed=jobs(s,"time_eval",6,choices)
        result,perf=collect(fixed,s["workers"],folder,"time_eval",clock=clocks["evaluation"])
        tick=time.perf_counter()
        summarize(s,fixed,result,perf)
        summary_seconds=time.perf_counter()-tick
    counts={"tune":(len(samples),len(cells(s))*s["tuning_seeds"]),
            "evaluation":(len(fixed),len(cells(s))*s["evaluation_seeds"])}
    estimate={name:(c["startup"]+(c["wall"]-c["startup"])*counts[name][1]/counts[name][0])/60
              for name,c in clocks.items()}
    return dict(workers=s["workers"],timing_seed_base=s["seed_base"]["time"],timed_cells=counts,
                measured_seconds=clocks,projected_minutes=estimate,
                total_minutes=sum(estimate.values())+summary_seconds*counts["evaluation"][1]/counts["evaluation"][0]/60)


def manifest():
    files=[SPEC,CARD,"research/window_comparison.py","experiments/window_noise.py","research/run.py"]
    return dict(files={n:io.digest((io.ROOT/n).read_bytes()) for n in files},python=sys.version.split()[0],
                packages={n:version(n) for n in ("numpy","scipy")})


def publish(path,data,verify):
    if verify:
        if io.read(path)!=data: raise ValueError(f"Mismatch: {path}")
    else:
        io.publish(path,data)


def table_text(summary,s):
    lines=["# 连续噪声实验结果","","每格为达标数/配对重复数及截断平均教师调用数。未达标按共同上限计费；不可执行的稠密 OT 单列。","","| K | 单事件上限 | QDM | 稠密 OT | 小批 OT | 物理拟合 |",
           "|---:|---:|---:|---:|---:|---:|"]
    for k,r in cells(s):
        methods=summary[key(k,r)]["methods"]
        best=min(v["restricted_mean_calls"] for v in methods.values() if "restricted_mean_calls" in v)
        entries=[]
        for m in ("qdm","dense-ot","mini-ot","physics"):
            v=methods[m]
            if "restricted_mean_calls" not in v:
                entries.append(f"不可执行（至少 {v['minimum_replay']}）")
                continue
            label=f"{v['hits']}/{v['n']} · {v['restricted_mean_calls']:,.1f}"
            entries.append("**"+label+"**" if v["restricted_mean_calls"]==best and v["hits"] else label)
        lines.append("| "+" | ".join([str(k),str(r),*entries])+" |")
    lines+=["","黑体为该行可执行方法中截断平均成本最低且有成功实例者。训练种子在所有条件间配对。单次和双次 Ramsey 误差、独立第三面板复核以及配对成本差见 comparison.json。"]
    return "\n".join(lines)+"\n"


def drive(s,folder,sig,verify=False):
    tune=jobs(s,"tune",s["tuning_seeds"])
    rows,_=collect(tune,s["workers"],folder,sig,verify)
    lock=calibrate(s,tune,rows)
    lock["signature"]=sig
    publish(folder/"configuration-lock.json",lock,verify)
    del rows
    locked=io.read(folder/"configuration-lock.json")
    evaluation=jobs(s,"evaluation",s["evaluation_seeds"],locked["indices"])
    rows,perf=collect(evaluation,s["workers"],folder,io.digest(io.canonical(locked)),verify)
    summary=summarize(s,evaluation,rows,perf)
    publish(folder/"comparison.json",summary,verify)
    report=table_text(summary,s)
    path=folder/"comparison.md"
    if verify:
        if path.read_text(encoding="utf-8")!=report: raise ValueError(f"Mismatch: {path}")
    else:
        with tempfile.NamedTemporaryFile(dir=folder,mode="w",encoding="utf-8",delete=False) as f:
            f.write(report)
            temp=f.name
        os.replace(temp,path)
    print(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("run","verify","time"))
    args=parser.parse_args()
    s=io.read(io.ROOT/SPEC)
    if args.action=="time":
        import json
        print(json.dumps(timing(s),indent=2))
        return
    meta=manifest()
    sig=io.digest(io.canonical(meta))
    folder=io.ROOT/"runs"/s["card"]/sig[:16]
    verify=args.action=="verify"
    if not verify: folder.mkdir(parents=True,exist_ok=True)
    publish(folder/"manifest.json",meta,verify)
    drive(s,folder,sig,verify)


if __name__=="__main__":
    main()
