"""Windows entry point. Use --calibrate for a stratified timing pilot, --run for all."""
import argparse
import hashlib
import itertools
import json
import multiprocessing as mp
import os
import platform
import sqlite3
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from statistics import mean,median
import psutil
from trials import CASES,METHODS,SIZES,TUNE,TEST,RATES,TRAIN_SHOTS,STEPS,run_trial,verify
from summary import make_report

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"
CELLS=list(itertools.product(CASES,SIZES,METHODS))
NTUNE=len(CELLS)*len(TUNE)*len(RATES)*2
NTEST=len(CELLS)*len(TEST)
TOTAL=NTUNE+NTEST


def fmt(seconds):
    seconds=round(seconds)
    return f"{seconds//3600:02d}:{seconds//60%60:02d}:{seconds%60:02d}"


@contextmanager
def exclusive():
    # OS lock is released on interpreter termination, including power loss.
    import msvcrt
    with (OUT/"run.lock").open("a+b") as f:
        if f.tell()==0:
            f.write(b"0"); f.flush()
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        except OSError as exc:
            raise RuntimeError("Another comparison process owns this output directory.") from exc
        try:
            yield
        finally:
            f.seek(0); msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)


def key(job):
    return json.dumps(list(job),separators=(",",":"))


def atomic(path,content):
    tmp=path.with_suffix(".tmp"); tmp.write_text(json.dumps(content,indent=2,ensure_ascii=False),encoding="utf8")
    os.replace(tmp,path)


def register(db):
    sources=[ROOT/"problems.py",ROOT/"trials.py",ROOT.parent/"circuit.py",ROOT.parent/"objectives.py"]
    protocol=dict(version=1,cases=CASES,qubits=SIZES,methods=METHODS,rates=RATES,scales=[0,1],
        tuning_seeds=TUNE,paired_seeds=TEST,steps=STEPS,shots=TRAIN_SHOTS,
        data="Synthetic training 2048, test independently sampled. Digits split 70:15:15, PCA fitted on train. Evaluation/selection use test/validation respectively.",
        primary="Continuous RMS-coordinate empirical W2; discrete TV; lowest validation error at 81920 shots; paired seed bootstrap. No average of W2 and TV.",
        encoder="Four independent normal latents, 4 linear + 12 fixed tanh features; trainable angle weights and eight Ry parameters; all methods share measurements.",
        sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    text=json.dumps(protocol,sort_keys=True)
    db.execute("CREATE TABLE IF NOT EXISTS metadata (k TEXT PRIMARY KEY, v TEXT)")
    db.execute("CREATE TABLE IF NOT EXISTS runs (k TEXT PRIMARY KEY, payload TEXT NOT NULL)")
    stored=db.execute("SELECT v FROM metadata WHERE k='protocol'").fetchone()
    if stored and stored[0]!=text:
        raise RuntimeError("Existing results use a different experiment protocol.")
    db.execute("INSERT OR IGNORE INTO metadata VALUES ('protocol',?)",(text,)); db.commit()
    atomic(OUT/"protocol.json",protocol)


def plan_tune():
    return [("tune",c,n,m,s,lr,k) for s,lr,k in itertools.product(TUNE,RATES,(0,1)) for c,n,m in CELLS]


def plan_test(rows):
    chosen={}
    for c,n,m in CELLS:
        def val(pair):
            lr,k=pair
            return mean(rows[key(("tune",c,n,m,s,lr,k))]["records"][-1]["primary"] for s in TUNE)
        chosen[c,n,m]=min(itertools.product(RATES,(0,1)),key=val)
    atomic(OUT/"chosen.json",{f"{c}/{n}/{m}":v for (c,n,m),v in chosen.items()})
    return [("test",c,n,m,s,*chosen[c,n,m]) for s in TEST for c,n,m in CELLS]


class Status:
    def __init__(self,db,previous):
        self.db=db; self.previous=previous; self.start=time.perf_counter(); self.last=0.
        self.tty=sys.stdout.isatty(); self.peak=0; self.parent=psutil.Process()
    def elapsed(self):
        return self.previous+time.perf_counter()-self.start
    def memory(self):
        processes=[self.parent]+self.parent.children(recursive=True)
        total=0
        for p in processes:
            try:
                total+=p.memory_info().rss
            except (psutil.NoSuchProcess,psutil.AccessDenied):
                pass
        self.peak=max(self.peak,total)
    def show(self,stage,done,total,eta=None,force=False,final=False):
        now=time.perf_counter()
        if not force and now-self.last<(1 if self.tty else 15):
            return
        self.last=now; self.memory()
        line=f"{stage} | {done}/{total} | elapsed {fmt(self.elapsed())} | ETA {fmt(eta) if eta is not None else 'estimating'}"
        print(line.ljust(100),end="\n" if final or not self.tty else "\r",flush=True)
        self.db.execute("INSERT OR REPLACE INTO metadata VALUES ('elapsed',?)",(str(self.elapsed()),)); self.db.commit()


def worker_ready(queue):
    # Materialize compiled signatures and load libraries before measuring throughput.
    import numpy as np
    from trials import angle_vjp,observables
    from circuit import readout,marginal
    from objectives import plan
    from problems import digits_data
    n=6; perm,s,sub=observables("round",n); theta=np.zeros(8); a=np.zeros((2,n))
    readout(theta,a,s,sub,np.zeros((2,2,3)),False)
    readout(theta,a,s,sub,np.empty((0,0,0)),True)
    angle_vjp(theta,a,s,sub,np.ones((2,2)),np.zeros((8,2,2,2,3)))
    marginal(theta,a,perm); plan(np.ones((2,2)),.2); digits_data()
    queue.put(os.getpid())


def batch(pool,jobs,rows,db,stage,status,total,est_rate=None,pilot=False):
    needed=[j for j in jobs if key(j) not in rows]
    completed=len(jobs)-len(needed) if pilot else len(rows)
    status.show(stage,completed,total,force=True)
    if not needed:
        return 0.
    it=pool.imap_unordered(run_trial,needed,chunksize=1)
    started=time.perf_counter(); ended=0
    while ended<len(needed):
        try:
            r=it.next(timeout=.7)
        except mp.TimeoutError:
            r=None
        if r is not None:
            k=key(r["job"]); rows[k]=r
            db.execute("INSERT INTO runs VALUES (?,?)",(k,json.dumps(r,allow_nan=False))); db.commit()
            ended+=1
        rate=ended/(time.perf_counter()-started) if ended>=6 else est_rate
        done=completed+ended
        status.show(stage,done,total,(total-done)/rate if rate else None)
    status.memory()
    return time.perf_counter()-started


def save_benchmark(rows,pilot,active_s,start_s,status,workers,existing_bench,actually_run):
    data=[rows[key(j)] for j in pilot]
    if active_s<=0 and existing_bench:
        return existing_bench
    if actually_run!=len(pilot) and existing_bench:
        return existing_bench
    measured=sum(r["wall_s"] for r in data)
    if active_s<=0 or actually_run!=len(pilot):
        efficiency=min(float(workers),max(1.,.75*workers))
        active_s=measured/efficiency
        origin="per-trial service times from saved results x assumed 75% parallel efficiency"
    else:
        origin="timed full length stratified pilot with parallel workers"
    factor=TOTAL/len(pilot)
    whole=start_s+active_s*factor
    remaining=max(0,TOTAL-len(rows))
    disk=(OUT/"runs.sqlite3").stat().st_size
    by_family={}
    for family in ("rare","gaussian","discrete","digits"):
        group=[r for r in data if family==category(r["job"][1])]
        by_family[family]=dict(count=len(group),mean_worker_wall_s=mean(r["wall_s"] for r in group),
                               mean_worker_cpu_s=mean(r["cpu_s"] for r in group))
    mem=psutil.virtual_memory()
    result=dict(source=origin,workers=workers,platform=platform.platform(),physical_cores=psutil.cpu_count(logical=False),
        logical_cores=os.cpu_count(),host_ram_gib=mem.total/2**30,pilot_trials=len(pilot),jobs_completed=len(rows),
        pilot_compute_wall_s=active_s,setup_s=start_s,effective_trials_per_s=len(pilot)/active_s,
        full_training_wall_s=whole,remaining_training_wall_s=start_s+active_s*remaining/len(pilot),
        forecast_range_s=[.75*whole,1.5*whole],full_worker_cpu_hours=sum(r["cpu_s"] for r in data)*factor/3600,
        sampled_peak_working_set_gib=status.peak/2**30,projected_db_mib=disk/max(1,len(rows))*TOTAL/2**20,
        tuning_trials=NTUNE,test_trials=NTEST,full_training_shots=TOTAL*TRAIN_SHOTS,
        remaining_training_shots=remaining*TRAIN_SHOTS,
        continuous_eval_shots=sum(j[1] not in ("parity","bars") for j in pilot)*factor*6*256*32,
        breakdown=by_family)
    atomic(OUT/"resource_estimate.json",result)
    return result


def category(case):
    if case.startswith("rare"): return "rare"
    if case in ("round","thin"): return "gaussian"
    return "digits" if case=="digits" else "discrete"


def run(args,db):
    register(db)
    rows={k:json.loads(v) for k,v in db.execute("SELECT k,payload FROM runs")}
    old=db.execute("SELECT v FROM metadata WHERE k='elapsed'").fetchone()
    status=Status(db,float(old[0]) if old else 0.)
    bench_path=OUT/"resource_estimate.json"
    bench=json.loads(bench_path.read_text(encoding="utf8")) if bench_path.exists() else {}
    pilot=[("tune",c,n,m,TUNE[0],.12,0) for c,n,m in CELLS]
    total=len(pilot) if args.calibrate else TOTAL
    done=lambda:sum(key(j) in rows for j in pilot) if args.calibrate else len(rows)
    pool=None
    try:
        status.show("Checking circuit, splits and gradients",done(),total,force=True)
        verify()
        need_pool=(done()<total)
        if need_pool:
            ctx=mp.get_context("spawn"); queue=ctx.Queue()
            status.show("Starting CPU workers",done(),total,force=True)
            pool=ctx.Pool(args.workers,initializer=worker_ready,initargs=(queue,))
            import queue as queue_module
            ready=set(); start=time.perf_counter()
            while len(ready)<args.workers:
                try:
                    ready.add(queue.get(timeout=1))
                except queue_module.Empty:
                    if time.perf_counter()-start>120:
                        raise RuntimeError("CPU workers failed to initialize within two minutes.")
                status.show("Starting CPU workers",done(),total)
        startup=time.perf_counter()-status.start
        if args.calibrate:
            missing=len(pilot)-done()
            runtime=batch(pool,pilot,rows,db,"Full-length timing pilot",status,total,pilot=True)
            bench=save_benchmark(rows,pilot,runtime,startup,status,args.workers,bench,missing)
        else:
            rate=bench.get("effective_trials_per_s") if bench.get("workers")==args.workers else None
            batch(pool,plan_tune(),rows,db,"Tuning on validation data",status,total,rate)
            jobs=plan_test(rows)
            batch(pool,jobs,rows,db,"Held-out comparison",status,total,rate)
            status.show("Writing paired comparisons and report",done(),total,force=True)
            make_report(OUT,{j[:5]:rows[key(j)] for j in jobs})
            status.memory()
            actual_path=OUT/"execution.json"
            if need_pool or not actual_path.exists():
                atomic(actual_path,dict(complete_trials=len(rows),tune=NTUNE,test=NTEST,
                    workers=args.workers,elapsed_this_run_s=time.perf_counter()-status.start,
                    cumulative_active_s=status.elapsed(),worker_cpu_hours=sum(r["cpu_s"] for r in rows.values())/3600,
                    sampled_process_tree_peak_gib=status.peak/2**30,training_shots=TOTAL*TRAIN_SHOTS,
                    sqlite_mib=(OUT/"runs.sqlite3").stat().st_size/2**20))
        status.show("Calibration complete" if args.calibrate else "Report complete",done(),total,0,True,True)
        if args.calibrate:
            print(json.dumps(bench,ensure_ascii=True),flush=True)
        else:
            print(OUT/"report.html",flush=True)
    except BaseException:
        status.show("Stopped; completed trials saved",done(),total,None,True,True)
        raise
    finally:
        if pool is not None:
            pool.terminate(); pool.join()


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--calibrate",action="store_true")
    mode.add_argument("--run",action="store_true")
    ap.add_argument("--workers",type=int,default=6)
    opts=ap.parse_args()
    if not 1<=opts.workers<=(os.cpu_count() or 1):
        ap.error("workers must be between 1 and the machine's logical CPU count.")
    OUT.mkdir(exist_ok=True)
    with exclusive(),sqlite3.connect(OUT/"runs.sqlite3") as connection:
        try:
            run(opts,connection)
        except KeyboardInterrupt:
            sys.exit(130)
