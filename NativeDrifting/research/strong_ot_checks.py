"""Isolated tests and calibration for the NATIVE-037 runner."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import os
import platform
import shutil
import statistics
import threading
import time

import strong_ot as run
from strong_ot import fj, fs, cj, old, io, np, ROOT, Progress
from strong_transport import advance, coverage, direction, sink_weights, matrices
from scipy.optimize import linear_sum_assignment
import psutil


def jobs_for_test(spec):
    lock = dict(choice={f"{m}-{c}-{k}":{"candidate":1} for m in spec["methods"]
                        for c in range(10) for k in spec["capacities"]})
    jobs = fj.jobs_for(spec,"eval",lock)
    if any(j.saved or j.base!=spec[spec["test"]] for j in jobs):
        raise ValueError("Timing or sanity check on real seeds")
    return jobs


def derivatives(spec):
    import torch
    torch.set_num_threads(1)
    eps, it = spec["epsilon"], spec["iterations"]
    rng = np.random.default_rng(spec["check"])

    def loss(f):
        c = 1-f
        v = torch.zeros(8,dtype=torch.float64)
        for _ in range(it):
            u = eps*(-np.log(8.)-torch.logsumexp((v[None,:]-c)/eps,dim=1))
            v = eps*(-np.log(8.)-torch.logsumexp((u[:,None]-c)/eps,dim=0))
        return (((u[:,None]+v[None,:]-c)/eps).exp()*c).sum()

    residuals = []
    for f in (rng.random((8,8)), rng.integers(0,5,(8,8))/4., np.eye(8), np.zeros((8,8))):
        x = torch.tensor(f,requires_grad=True)
        expected = -torch.autograd.grad(loss(x),x)[0].numpy()
        residuals.append(float(abs(sink_weights(f,eps,it)-expected).max()))
        penalty = -x.max(dim=0).values.clamp_min(.05).log().mean()*.5
        expected = -torch.autograd.grad(penalty,x)[0].numpy()
        ids, w = coverage(f,spec)
        g = np.zeros_like(f)
        g[ids,np.arange(8)] = w/8
        residuals.append(float(abs(expected-g).max()))
    if max(residuals)>1e-11:
        raise ValueError("Weight derivative mismatch")
    # Independent end-to-end derivative with noiseless measurement expectations.
    a = rng.normal(0,.32,(8,10))
    y = matrices(rng.normal(0,.32,(8,10)),2)
    shift = np.eye(10)[3]*np.pi/2
    def kernel(x,y):
        return abs(x.reshape(len(x),-1).conj() @ y.reshape(len(y),-1).T / 4)**2

    class Exact:
        def draw(self,side,m):
            return y,None
        def read(self, side, events, indices, q, shots, local, table=False):
            f = kernel(q,events[0])
            return shots*(f.ravel() if table else f[np.arange(len(q)),indices])

    def value(x, rule):
        b = matrices(x,2)
        f = kernel(b,y)
        if rule=="cov":
            v = (1-f)[linear_sum_assignment(-f)].mean()
        else:
            v = float(loss(torch.tensor(f))-.5*loss(torch.tensor(kernel(b,b))))
        if rule!="sink":
            v -= .5*np.log(f.max(0).clip(.05)).mean()
        return v
    err = []
    for rule in spec["methods"]:
        exact = Exact()
        exact.opened = [0,0]
        q = matrices(np.concatenate((a,a+shift,a-shift)),2)
        g = direction(exact,q,q,rule,spec)/8
        for i in range(8):
            d = np.zeros_like(a)
            d[i,3] = 1e-6
            err.append(float(abs(g[i]+(value(a+d,rule)-value(a-d,rule))/2e-6)))
    if max(err)>1e-8:
        raise ValueError(f"Shift mismatch {max(err)}")
    return dict(torch_error=max(residuals),shift_error=max(err))


def checks(spec,prior,source,info):
    with Progress("Torch + shifts",1) as bar:
        result = derivatives(spec)
        bar.advance()
    test = dict(spec,test="check",teachers=1,replicas=1,teacher_cap=1536,
                caps=[2048,4096],match_caps=[4096],match=32,test_panel=32,decay_after=2048,primary=4096)
    jobs = jobs_for_test(test)
    sig = old.signature(info)
    with Progress("Fast vs dense",len(jobs)) as bar:
        for j in jobs:
            ref = advance(j,4096,test,teacher_cap=1536,fast=False)
            fast = advance(j,4096,test,teacher_cap=1536)
            split = advance(j,4096,test,advance(j,2048,test))
            if fast!=ref or any(split[k]!=fast[k] for k in fast if k!="paid_teacher"):
                raise ValueError(f"Reference or resume changed {j.key}")
            bar.advance()
    result.update(signature=sig,checked=len(jobs))
    cpu, gpu = (fs.Grader(run.backend(k),spec["panel_id"]) for k in ("cpu","cuda"))
    with Progress("CPU/CUDA",2) as bar:
        errors, costs = [], []
        for cell in (5,9):
            j = next(j for j in jobs if j.cell==cell)
            j = replace(j,panel=1024)
            w = advance(j,4096,test)["weights"]
            outputs = []
            for grader in (cpu,gpu):
                start = perf_counter()
                s = grader.score(j,w,1.)
                aux = run.paired_metrics(grader,j,w,256)
                costs.append(perf_counter()-start)
                outputs.append(s+np.ravel(aux).tolist())
            errors.append(float(np.max(np.abs(np.subtract(*outputs)))))
            bar.advance()
        if max(errors)>1e-9:
            raise ValueError("FP64 grader mismatch")
        result.update(grading_error=max(errors),cpu_gpu_s=costs)
    with TemporaryDirectory() as tmp, cj.pool(2) as pool:
        folder = Path(tmp)
        norms = {(j.base,j.cell,j.instance):1. for j in jobs}
        subset = jobs[:3]
        run.stage(folder,sig,test,subset,pool,cpu,norms)
        rows = run.stage(folder,sig,test,jobs,pool,cpu,norms)
        if rows!=run.stage(folder,sig,test,jobs):
            raise ValueError("Resume verification failed")
        run.auxiliary(folder,sig,test,jobs,rows,cpu)
        aux = run.auxiliary(folder,sig,test,jobs,rows,None)
        if len(aux)!=len(jobs):
            raise ValueError("Missing auxiliary score")
        # Tuning uses a shared prefix before the decay boundary.
        tuning = fj.jobs_for(dict(test,tune_teachers=1),"tune")
        pair = [j for j in tuning if j.rule=="sink" and j.cell==4 and j.k==4][:2]
        combined = run.train_group((pair,test,None,None))
        for j,r in combined:
            if run.train_group(([j],test,None,None))[0][1]!=r:
                raise ValueError("Shared prefix mismatch")
    hist,rows,norms = run.history(spec,prior,source)
    table = []
    for i,cap in enumerate(spec["caps"]):
        arrays = {m:fs.cube(spec,[j for j in hist if j.rule==m],rows,lambda r:np.mean(r["points"][i]["scores"]))
                  for m in spec["reuse"]}
        table.extend(fs.comparisons(spec,"total",cap,arrays,"qdm"))
    run.check_history(table,source,spec)
    # Exercise the complete paired table and decision code on historical
    # placeholders, with no trial numbers persisted as study outcomes.
    mock = {j.key:np.zeros((2,4,2)) for j in hist}
    tiny = dict(spec,methods=["dot"],reuse=["qdm","ot"])
    table2,_ = run.summarize(tiny,hist,rows,mock,dict(challenger="dot"))
    run.check_history(table2,source,spec)
    result.update(reused=len(hist),norms=len(norms),historical_aggregates=len(table))
    folder = ROOT/"timing"
    folder.mkdir(exist_ok=True,parents=True)
    output = folder/("checks-"+sig[:16]+".json")
    if not output.exists():
        io.publish(output,result)
    print(result,flush=True)


def warmup(worker):
    j,spec = worker
    advance(j,1500,spec)
    return os.getpid()


def probe(pool, grader, test, jobs, sig):
    from tempfile import TemporaryDirectory
    norms = {(j.base,j.cell,j.instance):1. for j in jobs}
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        t = perf_counter()
        rows = run.stage(folder,sig,test,jobs,pool,grader,norms)
        pipeline = perf_counter()-t
        t = perf_counter()
        aux = run.auxiliary(folder,sig,test,jobs,rows,grader)
        matching = perf_counter()-t
        t = perf_counter()
        if rows!=run.stage(folder,sig,test,jobs) or aux!=run.auxiliary(folder,sig,test,jobs,rows,None):
            raise ValueError("Readback mismatch")
        return dict(pipeline=pipeline,matching=matching,verify=perf_counter()-t,
                    digest=old.signature([rows,aux]))


def monitor(done,record):
    process = psutil.Process()
    while not done.wait(.4):
        try:
            rss = sum(p.memory_info().rss for p in [process]+process.children())
            record["peak_rss_mib"] = max(record["peak_rss_mib"],int(rss/2**20))
            record["min_free_mib"] = min(record["min_free_mib"],int(psutil.virtual_memory().available/2**20))
        except psutil.Error:
            pass


def benchmark(spec,prior,source,info):
    sig = old.signature(info)
    folder = ROOT/"timing"
    checks = io.read(folder/("checks-"+sig[:16]+".json"))
    if checks["signature"]!=sig:
        raise ValueError("Run check first")
    test = dict(spec,test="bench",teachers=1,replicas=1,teacher_cap=8192,
                caps=[65536],match_caps=[65536])
    jobs = jobs_for_test(test)
    with Progress("Warm GPU",1) as bar:
        grader = fs.Grader(run.backend("cuda"),spec["panel_id"])
        j = next(j for j in jobs if j.cell==9)
        grader.score(j,np.zeros((j.k,34)),1.)
        bar.advance()
    torch = grader.torch
    out = dict(signature=sig,hardware=platform.processor(),physical=psutil.cpu_count(False),
               threads=psutil.cpu_count(),ram_gib=psutil.virtual_memory().total/2**30,
               free_gib=psutil.virtual_memory().available/2**30,free_disk=shutil.disk_usage(ROOT).free,
               gpu=torch.cuda.get_device_name(),free_gpu_mib=torch.cuda.mem_get_info()[0]/2**20,
               root=test["bench"],paths=len(jobs),runs=[])
    if out["free_gib"]<7 or out["free_gpu_mib"]<3000:
        raise RuntimeError("Insufficient free memory for calibration")
    plan = [(8,1),(12,1),(16,1),(8,2)]
    for n,threads in plan+plan[::-1]:
        print(f"Bench {len(out['runs'])+1}/{2*len(plan)} | {n} workers x{threads}",flush=True)
        row = dict(workers=n,blas=threads,peak_rss_mib=0,min_free_mib=999999)
        done = threading.Event()
        observer = threading.Thread(target=monitor,args=(done,row),daemon=True)
        observer.start()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        try:
            os.environ["NATIVE037_BLAS"] = str(threads)
            with cj.pool(n) as pool:
                with Progress("Warm CPU",n) as bar:
                    hot = next(j for j in jobs if j.cell==9 and j.rule=="sink")
                    for _ in cj.consume(pool.imap_unordered(warmup,[(hot,test)]*n),bar):
                        bar.advance()
                row["startup"] = perf_counter()-start
                row.update(probe(pool,grader,test,jobs,sig))
        finally:
            done.set()
            observer.join()
        row.update(peak_gpu_mib=torch.cuda.max_memory_reserved()/2**20)
        row["seconds"] = sum(row[k] for k in ("pipeline","matching","verify"))
        row["reads_per_s"] = len(jobs)*65536/row["pipeline"]
        print(row,flush=True)
        out["runs"].append(row)
    if len({r["digest"] for r in out["runs"]})!=1:
        raise ValueError("Worker count changed numerics or bills")
    candidates = []
    for n,threads in plan:
        rows = [r for r in out["runs"] if (r["workers"],r["blas"])==(n,threads)]
        median = lambda k:statistics.median(r[k] for r in rows)
        # Relative sizes: train 192x, S 56x, OT256 64x, receipts 32x.
        minutes = (median("startup")+192*median("pipeline")+64*median("matching")+32*median("verify"))/60
        if min(r["min_free_mib"] for r in rows)>2048:
            candidates.append(dict(workers=n,blas=threads,minutes=minutes,median=median("seconds")))
    best = min(candidates,key=lambda r:r["minutes"])
    out.update(candidates=candidates,verified=True,**best)
    io.publish(folder/f"bench-{sig[:16]}-{time.time_ns()}.json",out)
    selected = folder/"selected.json"
    tmp = folder/f"selected-{os.getpid()}.tmp"
    io.publish(tmp,out)
    os.replace(tmp,selected)
    print("Selected",best,flush=True)
