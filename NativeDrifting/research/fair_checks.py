"""Independent development-only regression tests and local runtime calibration."""
from dataclasses import replace
from math import comb
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import fair_jobs as fj
from fair_jobs import cj, io, old
import fair_scores as fs
import fair_training as ft
from fair_baselines import experiment, stage
from curve_progress import Progress
from curve_score import backend
from shared_circuits import CELLS, rng_for, X, Y, Z, I
from shared_scoring import teacher_for, spread
from budget_path import matrices
import numpy as np


def algebra(spec):
    rng = rng_for(spec["check"])
    for p in np.linspace(0,1,25):
        coeff = ft.kernel_table("energy")
        expectation = sum(comb(7,h)*p**h*(1-p)**(7-h)*coeff[h] for h in range(8))
        deriv = sum(comb(2*j,j)/4**j*p**j/2 for j in range(8))
        np.testing.assert_allclose(expectation,deriv,atol=1e-12)
    # Known Choi transfer with signed Y; two independent copies of the same event.
    angles = rng.normal(size=(2,10))
    u = matrices(angles,2)
    by_trace = [[np.trace(a @ v @ b @ v.conj().T).real/4 for site in (0,1)
                 for a,b in [(np.kron(x,I),np.kron(y,I)) if site==0 else (np.kron(I,x),np.kron(I,y))
                              for x in (X,Y,Z) for y in (X,Y,Z)]] for v in u]
    np.testing.assert_allclose(fs.transfer(u),by_trace,atol=1e-13)
    truth = ft.moments(np.array(by_trace),np.array(by_trace))
    draws = np.concatenate([ft.pauli_sweep(np.tile(u,(500,1,1)),2,rng,2) for _ in range(24)])
    sample = ft.moments(draws[:,0],draws[:,1])
    errors = [float(np.max(abs(x-y))) for x,y in zip(truth,sample)]
    if max(errors) > .04:
        raise ValueError("Shadow moment mismatch")
    for cell,params in ((4,(.21,.7)),(7,(.33,.9))):
        p,w = params
        if cell==4:
            c = np.exp(1j*p)*np.sinc(w/np.pi)
            r = [[c.real,-c.imag,0],[c.imag,c.real,0],[0,0,1]]
        else:
            c = np.sinc(2*w/np.pi)
            r = np.diag([p+(1-p)*c,c,1-p+p*c])
        np.testing.assert_allclose(fs.fit_physics(cell,r),params,atol=1e-10)
    # Symmetrize two independent batches. The frozen-query side then gives half
    # the full derivative even when the assignment changes between batches.
    a,b = rng.normal(size=(2,4,10))
    direction = rng.normal(size=(4,10))
    eps = 1e-6
    def score(x,y):
        overlap = matrices(x,2).reshape(4,-1).conj() @ matrices(y,2).reshape(4,-1).T
        mat = abs(overlap/4)**2
        return mat[ft.linear_sum_assignment(-mat)].mean()
    d2 = rng.normal(size=(4,10))
    full = (score(a+eps*direction,b+eps*d2)-score(a-eps*direction,b-eps*d2))/(4*eps)
    single = (score(a+eps*direction,b)-score(a-eps*direction,b)
              +score(b+eps*d2,a)-score(b-eps*d2,a))/(4*eps)
    np.testing.assert_allclose(full,single,atol=1e-9)
    return errors


def paths(spec):
    orig = io.read(io.ROOT/cj.SPEC)
    jobs = cj.build(dict(orig,teachers=1,replicas=1),test=True)
    with Progress("Legacy + resume",len(jobs)+len(spec["methods"])*2) as bar:
        for j in jobs:
            j = replace(j,base=spec["check"])
            old_path = fj.legacy(j,4096)
            k = replace(j,config=(*j.config,4096,1.))
            new_path = ft.advance(k,4096)
            if any(old_path[name]!=new_path[name] for name in old_path):
                raise ValueError("Legacy mismatch "+j.key)
            if j.rule=="ot":
                for name in ["ot_fixed",*spec["forks"]]:
                    fork = replace(k,rule=name,config=(*j.config,4096,.25 if name.endswith("slow") else 1.))
                    suffix = ft.advance(fork,8192,old_path)
                    if name=="ot_fixed" and suffix!=ft.advance(k,8192):
                        raise ValueError("OT fork failed")
                    if suffix["executed"]["inverse"] != 8192:
                        raise ValueError("Fork cap")
            bar.advance()
        for cell in (4,9):
            for rule in spec["methods"]:
                k = replace(j,base=spec["check"],cell=cell,rule=rule,config=(.03,False,8,1024,.25))
                whole = ft.advance(k,8192,None,1024)
                part = ft.advance(k,8192,ft.advance(k,1777),1024)
                if whole["paid_teacher"] is None or whole["paid_teacher"]["paid"]["teacher"]>1024:
                    raise ValueError("Passive teacher cap")
                for name in whole:
                    if name!="paid_teacher" and whole[name] != part[name]:
                        raise ValueError(f"Resume changed {name} for {rule}")
                bar.advance()


def accelerated_checks(spec):
    from fair_accel import matrices as compiled
    from budget_path import ExchangeBlocks
    rng = rng_for(spec["check"], 321)
    peak = 0.
    with Progress("FP64 + cache",6) as bar:
        for n in range(1,7):
            a = rng.normal(size=(16,6*n-2))
            peak = max(peak,float(abs(compiled(a,n)-matrices(a,n)).max()))
            bar.advance()
    if peak > 1e-13:
        raise ValueError("Compiled circuit mismatch")
    test = dict(spec,test="check",tune_teachers=1)
    jobs = [j for j in fj.jobs_for(test,"tune") if j.candidate==1 and j.k==4]
    grader = fs.Grader(backend("cuda"),spec["panel_id"])
    gaps = []
    with cj.pool(2) as pool, fj.exchange.cache(jobs,pool,Progress,cj.consume,limit=768) as handles:
        with Progress("Old vs new",len(jobs)) as bar:
            for j in jobs:
                seed = fj.exchange.key(j)
                with fj.exchange.view(handles.get(seed)) as cache:
                    if cache is not None:
                        teacher = teacher_for(*seed[:3])
                        ref = ExchangeBlocks(teacher).draw(rng_for(*seed,2,0),len(cache))
                        np.testing.assert_allclose(cache,ref[:,fj.exchange.triangle(6)[0]],atol=1e-13,rtol=0)
                    old_path = ft.advance(j,8192,teacher_cap=1024,fast=False)
                    fast_path = ft.advance(j,8192,teacher_cap=1024,cache=cache)
                    if old_path != fast_path:
                        raise ValueError("Weights, Adam, RNG or bill mismatch: "+j.key)
                    if j.rule=="ot":
                        w = fast_path["weights"]
                        norm = spread(*seed[:3])
                        base = fs.Panels.score(grader,j,w,norm)
                        fast = grader.score(j,w,norm)
                        gaps.append(float(np.max(np.abs(np.subtract(base,fast)))))
                    bar.advance()
    if not np.isfinite(gaps).all() or max(gaps)>1e-10:
        raise ValueError("Grade changed")
    print("FP64 max errors (matrix, two-panel score):",peak,max(gaps),flush=True)


def checks(spec, info, workers):
    with Progress("Moments + kernels",1) as bar:
        errors = algebra(spec)
        bar.advance()
    paths(spec)
    accelerated_checks(spec)
    test = dict(spec,test="check",test_panel=32,tune_teachers=2,teachers=2,replicas=1,capacities=[4],
                caps=[1024,2048,3072,4096,8192],primary=4096,decay_after=1024,teacher_cap=1024)
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        use = dict(info,testing=test)
        jobs = fj.jobs_for(test,"tune")
        sig = old.signature(use)
        with cj.pool(min(4,workers)) as pool:
            norms = old.denominators(path,jobs,pool)
            try:
                stage(path,sig,test,jobs,pool,fs.Grader("cpu",test["panel_id"]),norms,info["source"],3)
            except KeyboardInterrupt:
                if len(list((path/"tune").glob("*.json"))) != 3:
                    raise
            else:
                raise ValueError("Interrupt check failed")
        # CPU vs CUDA scores must agree, old files must be retained, and the lock must replay.
        other = path/"tune"/(next((path/"tune").glob("*.json")).name)
        pristine = other.read_bytes()
        first = experiment(test,use,path,workers)
        second = experiment(test,use,path,workers,True)
        if first!=second or pristine!=other.read_bytes() or not first["teacher_covered"]:
            raise ValueError("Invalid resume or summary")
        j = jobs[0]
        receipt = path/"tune"/(j.key+".json")
        row = fj.cached(receipt,sig,j,test)
        point = row["points"][0]
        norm = norms[j.base,j.cell,j.instance]
        for mode in ("cpu","cuda"):
            scores = fs.Grader(mode,test["panel_id"]).score(j,point["weights"],norm)
            np.testing.assert_allclose(scores,point["scores"],atol=1e-7)
        receipt.write_text('{"row":{},"sha256":"damaged"}',encoding="utf8")
        try:
            fj.cached(receipt,sig,j,test)
        except ValueError:
            pass
        else:
            raise ValueError("Tampered receipt accepted")
    print("Self-check passed. Shadow max absolute errors:",errors)


def benchmark(spec,info,workers):
    test = dict(spec,test="bench",tune_teachers=2)
    jobs = [j for j in fj.jobs_for(test,"tune") if j.candidate==0]
    report = dict(workers=workers,paths=len(jobs),root=spec["bench"],timings=[])
    with Progress("CUDA",1) as bar:
        grader = fs.Grader(backend("cuda"),spec["panel_id"])
        bar.advance()
    with cj.pool(workers) as pool, TemporaryDirectory() as tmp:
        norms = old.denominators(Path(tmp),jobs,pool)
        for cap in (8192,32768,65536):
            busy = {m:0. for m in spec["methods"]}
            sample = []
            started = time.monotonic()
            subset = [replace(j,budgets=(cap,)) for j in jobs]
            with fj.exchange.cache(subset,pool,Progress,cj.consume,limit=cap//8) as handles:
                cache_seconds = time.monotonic()-started
                with Progress(f"CPU {cap}",len(jobs),work=sum(map(fj.cost,jobs))) as bar:
                    args = fj.batches(subset,test,info["source"],handles)
                    for group in cj.consume(pool.imap_unordered(fj.train_group,args),bar):
                        for j,row,dt in group:
                            bill = row["points"][-1]["executed"]
                            if bill["teacher"]+bill["student"] != cap:
                                raise ValueError("Timing cap mismatch")
                            busy[j.rule] += dt
                            sample.append((j,row))
                            bar.advance(weight=fj.cost(j))
            duration = time.monotonic()-started
            if cap==32768:
                grading_sample = sample
            report["timings"].append(dict(cap=cap,wall=duration,cache_seconds=cache_seconds,worker_seconds=busy,
                                          digest=old.signature(sorted((j.key,r) for j,r in sample)),
                                          reads_per_second=cap*len(jobs)/duration))
        warm = grading_sample[0]
        grader.score(warm[0],warm[1]["points"][0]["weights"],1.)
        with Progress("Score + receipt",len(grading_sample)) as bar:
            started = time.monotonic()
            writing = 0.
            for j,row in grading_sample:
                norm = norms[j.base,j.cell,j.instance]
                fj.grade(j,row,grader,norm,test)
                fj.audit(j,row,test)
                if j.rule=="shadow":
                    state = ft.advance(j,4096)
                    grader.extras(j,state,norm)
                tick = time.monotonic()
                io.publish(Path(tmp)/(j.key+".json"),row)
                writing += time.monotonic()-tick
                bar.advance()
            report["score_seconds"] = time.monotonic()-started
            report["write_seconds"] = writing
            report["peak_gpu_mib"] = grader.torch.cuda.max_memory_allocated()/2**20
    token = old.signature(info)[:16]
    folder = fj.ROOT/"timing"
    folder.mkdir(parents=True,exist_ok=True)
    report["signature"] = token
    io.publish(folder/f"{token}-{time.time_ns()}.json",report)
    print(token,workers,"workers | CPU", [round(t["wall"],3) for t in report["timings"]],
          "| score+write",round(report["score_seconds"],3))
