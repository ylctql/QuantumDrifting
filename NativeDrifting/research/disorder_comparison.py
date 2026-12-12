"""Run NATIVE-013, calibrate on independent teachers, lock, confirm, and verify."""
import argparse
from collections import defaultdict
from importlib.metadata import version
from itertools import product
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tempfile
import time

for setting in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[setting] = "1"

import numpy as np
from scipy.stats import chi2, norm
from scipy.special import rel_entr
import run as io
sys.path.insert(0,str(io.ROOT/"experiments"))
from disorder_source import Chain, Score, moments, oracle_reference, rng_for
from disorder_train import draw_histograms, measurement_arms, neural, signal_check

SPEC = "research/protocols/NATIVE-013.json"
CARD = "research/cards/NATIVE-013.md"
FILES = [SPEC,CARD,"research/disorder_comparison.py","research/disorder_report.py",
         "experiments/disorder_source.py","experiments/disorder_train.py","research/run.py"]
TIMING = io.ROOT/"research/notes/NATIVE-013-timing.json"
from disorder_report import aggregate, hit_cost, render


def conditions(s):
    return list(product(s["qubits"],s["families"],s["branches"],s["replay"]))


def condition_id(cell):
    n,f,k,r = cell
    return f"n{n}-{f}-k{k}-r{r or 'free'}"


def task_id(job):
    _,cell,i,j,_,_ = job
    return f"{condition_id(cell)}-t{i:03d}-s{j}"


def jobs(s,stage,count,replicates,lock=None):
    return [(stage,cell,i,j,s,None if lock is None else lock[condition_id(cell)])
            for i in range(count) for j in range(replicates) for cell in conditions(s)]


def worker(job):
    stage,cell,i,j,s,choices = job
    n,f,k,r = cell
    base,fi = s["seeds"][stage],s["families"].index(f)
    chain = Chain(n,f)
    truth = chain.prior(f,rng_for(base,n,fi,i,1))
    score = Score(chain,truth,rng_for(base,n,fi,i,2),s["probes_per_panel"])
    # Same nested starts, streams and teacher laws across replay settings and methods.
    init_rng = rng_for(base,n,fi,i,j,3)
    initial = init_rng.normal(0,.44,(k,2*n-1))
    initial[:,n:] += .52
    configs = [(m,h,grid[h]) for m,grid in s["candidates"].items()
               for h in (range(len(grid)) if choices is None else [choices[m]])]
    start = time.perf_counter()
    fits = {}
    seconds_by_arm = {}
    budgets = s["budgets"]
    for m,h,cfg in configs:
        if m in ("physics","shadow"):
            continue
        src_rng = rng_for(base,n,fi,i,j,4)
        def draw(size):
            return chain.draw(truth,src_rng,size)
        tick = time.perf_counter()
        fits[m,h] = neural(m,cfg,chain,draw,k,r,initial,rng_for(base,n,fi,i,j,5),score,budgets)
        seconds_by_arm[f"{m}/{h}"] = time.perf_counter()-tick
    measurement_start = time.perf_counter()
    readings = list(draw_histograms(chain,f,truth,rng_for(base,n,fi,i,j,6),budgets))
    fits.update(measurement_arms(chain,f,readings,score,budgets,
                                 [c for c in configs if c[0] in ("physics","shadow")],seconds_by_arm))
    data = {m:{str(h):fits[m,h] for name,h,_ in configs if name==m} for m in s["candidates"]}
    data["signal"] = float(np.sqrt(np.mean(score.truth[:,1,:]**2)))
    data["oracle_k"] = oracle_reference(chain,truth,k,score)
    data["initial_joint"] = score.errors(*moments(chain.bloch(chain.states(initial))))[2][0]
    # Nonoverlapping halves provide an observable signal-power diagnostic without an oracle.
    half = budgets.index(budgets[-1]//2)
    c1 = signal_check(chain,f,readings[half],score)
    c2 = signal_check(chain,f,readings[-1]-readings[half],score)
    data["paid_covariance_power"] = float(c1@c2/len(c1))
    return task_id(job),data,[measurement_start-start,time.perf_counter()-measurement_start],seconds_by_arm


def audit(job,data):
    _,cell,_,_,s,choices = job
    diagnostics = {"signal","paid_covariance_power","oracle_k","initial_joint"}
    if (set(data)!=set(s["candidates"])|diagnostics or
        not np.isfinite([data[k] for k in diagnostics]).all()):
        raise ValueError("Unexpected observation")
    for method,grid in s["candidates"].items():
        ids = range(len(grid)) if choices is None else [choices[method]]
        if set(data[method])!={str(h) for h in ids}:
            raise ValueError("Incomplete candidate panel")
        for fit in data[method].values():
            if [x["budget"] for x in fit["curve"]]!=s["budgets"]:
                raise ValueError("Incomplete budget path")
            previous = np.zeros(5,int)
            measurement = method in ("physics","shadow")
            for point in fit["curve"]+[dict(bill=fit["executed"],budget=s["budgets"][-1])]:
                p,q,e,peak,inv = point["bill"]
                if (p>point["budget"] or min(p,q,e,peak,inv)<0 or (cell[3] and peak>cell[3])
                    or p>e*peak or inv!=(0 if measurement else p+q)
                    or np.any(np.asarray(point["bill"])<previous)):
                    raise ValueError("Resource audit failed")
                if "error" in point:
                    err = np.array(point["error"])
                    if err.shape!=(3,3) or not np.isfinite(err).all() or np.min(err)<0:
                        raise ValueError("Bad panel metric")
                previous = np.asarray(point["bill"])


def collect(items,workers,folder=None,signature=None,verify=False):
    stage = items[0][0]
    path = None if folder is None else folder/stage
    if path is not None and not verify:
        path.mkdir(exist_ok=True)
    rows,todo,measures = {},[],[]
    taskmap = {task_id(x):x for x in items}
    if len(taskmap)!=len(items):
        raise ValueError("Duplicate jobs")
    tick = time.monotonic()
    last = -1e8
    cached = 0
    tty = sys.stderr.isatty()
    def show(label,final=False,force=False):
        nonlocal last
        now = time.monotonic()
        if not (final or force) and now-last < (.6 if tty else 30):
            return
        last = now
        done,total = len(rows),len(items)
        elapsed = now-tick
        rate = (done-cached)/elapsed if elapsed and done>cached else 0
        eta = f"  ETA {(total-done)/rate/60:.1f} min" if rate else ""
        line = f"{stage} {label}  {done}/{total}  elapsed {elapsed/60:.1f} min{eta}"
        print(("\r"+line.ljust(96)) if tty else line,file=sys.stderr,
              end="\n" if final or not tty else "",flush=True)
    def unpack(filename,key):
        rec = io.read(filename)
        body = rec["body"]
        if rec["sha256"]!=io.digest(io.canonical(body)) or (body["signature"],body["id"])!=(signature,key):
            raise ValueError(f"Receipt mismatch {filename}")
        audit(taskmap[key],body["data"])
        perf = rec["arm_seconds"]
        expected = {f"{m}/{h}" for m in taskmap[key][4]["candidates"] for h in body["data"][m]}
        if (set(perf)!=expected or not all(np.isfinite(v) and v>=0 for v in perf.values())
            or rec["perf_sha256"]!=io.digest(io.canonical(perf))):
            raise ValueError(f"Invalid timing {filename}")
        return dict(body["data"],_seconds=perf)
    pool = None
    try:
        for key,job in taskmap.items():
            filename = path/(key+".json") if path is not None else None
            if filename is not None and (verify or filename.exists()):
                rows[key] = unpack(filename,key)
                show("checking receipts")
            else:
                todo.append(job)
        cached = len(rows)
        tick = time.monotonic()
        show("verified" if verify else "ready",not todo,True)
        if todo:
            pool = mp.get_context("spawn").Pool(min(workers,len(todo)))
            stream = pool.imap_unordered(worker,todo,chunksize=1)
            while len(rows)<len(items):
                try:
                    key,data,speeds,arm_times = stream.next(timeout=.5)
                except mp.TimeoutError:
                    show("running")
                    continue
                audit(taskmap[key],data)
                if path is not None:
                    body = dict(signature=signature,id=key,data=data)
                    filename = path/(key+".json")
                    try:
                        io.publish(filename,dict(body=body,sha256=io.digest(io.canonical(body)),
                                   arm_seconds=arm_times,perf_sha256=io.digest(io.canonical(arm_times))))
                    except ValueError:
                        prior = unpack(filename,key)
                        arm_times = prior.pop("_seconds")
                        if prior!=data:
                            raise ValueError(f"Concurrent runs disagree: {key}")
                rows[key] = dict(data,_seconds=arm_times)
                measures.append([key,*speeds])
                show("running")
            pool.close()
            pool.join()
            pool = None
            show("complete",True)
    except BaseException:
        if pool is not None:
            pool.terminate()
            pool.join()
        show("interrupted/failed",True)
        raise
    return rows,measures,time.monotonic()-tick


def calibrate(s,items,rows):
    groups = defaultdict(list)
    for job in items:
        groups[condition_id(job[1])].append(rows[task_id(job)])
    lock = {}
    for cell,panel in groups.items():
        lock[cell] = {}
        for m,grid in s["candidates"].items():
            def objective(h):
                # Equal weight per log-budget and development teacher, two validation panels.
                return np.mean([np.array([p["error"] for p in d[m][str(h)]["curve"]])[:, :2,0]
                                for d in panel])
            lock[cell][m] = min(range(len(grid)),key=objective)
    return lock


def plan_size(s,items,rows,choices):
    ndev = s["development_teachers"]
    z = norm.isf(.05/12) + norm.ppf(.8)
    inflation = np.sqrt((ndev-1)/chi2.ppf(.2,ndev-1))
    scenarios = {}
    needed = s["confirmation_teachers"]
    for rival in ("dense-ot","debiased-ot","physics"):
        block = [[] for _ in range(ndev)]
        for job in items:
            _,cell,i,_,_,_ = job
            if cell[1]=="offset":
                continue
            picks = choices[condition_id(cell)]
            def outcome(method):
                fit = rows[task_id(job)][method][str(picks[method])]
                errors = np.asarray([p["error"] for p in fit["curve"]])
                return np.array(hit_cost(errors,s["budgets"],s["primary_threshold"]))
            a,b = outcome("qdm"),outcome(rival)
            block[i].append([*(a-b),b[0]])
        values = np.array(block).mean(axis=1)
        for col,(measure,margin) in enumerate((("cost",.2*values[:,2].mean()),("success",.05))):
            sd = inflation*values[:,col].std(ddof=1)
            estimate = int(np.ceil((z*sd/margin)**2))
            needed = max(estimate,needed)
            scenarios[f"{rival}/{measure}"] = dict(planning_sd=float(sd),effect=float(margin),n=estimate)
        adverse = float(np.maximum(-values[:,1],0).mean())
        if adverse<.05:
            div = rel_entr(adverse,.05)+rel_entr(1-adverse,.95)
            bound_n = int(np.floor(np.log(12/.05)/div)+1)
        else:
            bound_n = s["confirmation_max"]+1
        scenarios[f"{rival}/bounded_success"] = dict(adverse=adverse,n=bound_n,
                                                     attainable_at_dev_mean=adverse<.05)
        needed = max(needed,bound_n)
    picked = min(s["confirmation_max"],int(np.ceil(needed/16)*16))
    return dict(teachers=picked,unbounded_request=needed,planning_cap_binds=needed>picked,scenarios=scenarios)


def manifest():
    return dict(files={f:io.digest((io.ROOT/f).read_bytes()) for f in FILES},
                python=sys.version.split()[0],packages={n:version(n) for n in ("numpy","scipy")})


def drive(s,folder,sig,verify=False):
    def publish(name,data):
        file = folder/name
        if verify:
            if io.read(file)!=data:
                raise ValueError(f"Failed to reproduce {name}")
        else:
            io.publish(file,data)
    dev = jobs(s,"development",s["development_teachers"],1)
    rows,_,_ = collect(dev,s["workers"],folder,sig,verify)
    choices = calibrate(s,dev,rows)
    plan = plan_size(s,dev,rows,choices)
    lock = dict(signature=sig,choices=choices,sample_size=plan)
    publish("configuration-lock.json",lock)
    del rows
    s = dict(s,confirmation_teachers=plan["teachers"])
    print(f"Locked {plan['teachers']} independent teacher draws per condition; requested {plan['unbounded_request']} before cap.",flush=True)
    confirm = jobs(s,"confirmation",s["confirmation_teachers"],s["paired_seeds"],choices)
    rows,_,_ = collect(confirm,s["workers"],folder,io.digest(io.canonical(lock)),verify)
    result = aggregate(s,conditions(s),condition_id,rows)
    result["sample_size_plan"] = plan
    publish("comparison.json",result)
    report = render(result)
    file = folder/"comparison.md"
    if verify:
        if file.read_text(encoding="utf-8")!=report:
            raise ValueError("Summary text differs")
    else:
        with tempfile.NamedTemporaryFile(dir=folder,mode="w",encoding="utf-8",delete=False) as stream:
            stream.write(report)
        os.replace(stream.name,file)
    print(file,flush=True)


def timing(s):
    # Every cell is timed at two budgets, before and after an independent timing-only lock.
    results = {}
    choices = None
    for cap in (4096,16384):
        spec = dict(s,budgets=[v for v in s["budgets"] if v<=cap])
        tasks = jobs(spec,"timing",1,1)
        rows,perf,wall = collect(tasks,s["workers"])
        if choices is None:
            choices = calibrate(spec,tasks,rows)
        _,locked_perf,locked_wall = collect(jobs(spec,"timing",1,1,choices),s["workers"])
        results[str(cap)] = dict(development=dict(wall=wall,service=perf),
                                 confirmation=dict(wall=locked_wall,service=locked_perf))
    # One representative full-budget six-worker wave also captures costly high-budget mixture fits.
    cells = conditions(s)
    probes = [cells[h] for h in (0,5,10,13,18,23)]
    tasks = [("timing",cell,1,0,s,choices[condition_id(cell)]) for cell in probes]
    _,full_perf,full_wall = collect(tasks,s["workers"])
    results["full_wave"] = dict(wall=full_wall,service=full_perf)
    projections = {}
    for stage in ("development","confirmation"):
        small,big = [results[str(c)][stage]["wall"] for c in (4096,16384)]
        projections[stage] = big+(s["budgets"][-1]-16384)*max(big*.40,big-small)/12288
    # Estimate imbalance from an actual full-budget concurrent wave; scale by aggregate service.
    ncell = len(conditions(s))
    full_time = sum(a+b for _,a,b in full_perf)*ncell/len(probes)/s["workers"]
    lo,hi = sorted([projections["confirmation"],full_time])
    counts = (s["confirmation_teachers"],s["confirmation_max"])
    hours = {str(n):[(projections["development"]*s["development_teachers"]+x*n*s["paired_seeds"])/3600
                     for x in (lo,hi)] for n in counts}
    return dict(measured=results,workers=s["workers"],cells_per_sample=ncell,
                projected_hours=hours,timing_model="two-cap extrapolation and a full-budget locked wave")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["run","verify","time","smoke"])
    parser.add_argument("--confirm",action="store_true")
    args = parser.parse_args()
    s = io.read(io.ROOT/SPEC)
    if args.action=="time":
        data = timing(s)
        TIMING.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
        print(json.dumps({k:v for k,v in data.items() if k!="measured"}))
        return
    if args.action=="smoke":
        check = Chain(4,"domains")
        angles = rng_for(813).normal(size=(2,7))
        states = check.states(angles)
        basis_means = np.stack([(abs(states@u.T)**2)@check.z for u in check.transforms],axis=2)
        np.testing.assert_allclose(basis_means.reshape(2,-1),check.bloch(states),atol=1e-12)
        def overlap(x):
            return abs(np.vdot(states[1],check.states(x)))**2
        delta = np.eye(7)[2]
        exact_shift = (overlap(angles[0]+np.pi*delta/2)-overlap(angles[0]-np.pi*delta/2))/2
        np.testing.assert_allclose(exact_shift,(overlap(angles[0]+1e-5*delta)-overlap(angles[0]-1e-5*delta))/2e-5,
                                   atol=1e-9)
        s = dict(s,qubits=[4,6],families=["domains"],branches=[4],replay=[12],
                 budgets=[128,256,512,1024],development_teachers=2,confirmation_teachers=3,confirmation_max=3,paired_seeds=2,
                 seeds={**s["seeds"],"development":53013,"confirmation":63013})
        with tempfile.TemporaryDirectory(dir=io.ROOT/"runs") as tmp:
            folder = Path(tmp)
            drive(s,folder,"smoke")
            drive(s,folder,"smoke",True)
        return
    if args.action=="run" and not args.confirm:
        parser.error("Pass --confirm for the preregistered independent comparison after the automatic lock")
    meta = manifest()
    sig = io.digest(io.canonical(meta))
    folder = io.ROOT/"runs"/s["card"]/sig[:16]
    if args.action=="run":
        folder.mkdir(parents=True,exist_ok=True)
        io.publish(folder/"manifest.json",meta)
    elif io.read(folder/"manifest.json")!=meta:
        raise ValueError("Manifest mismatch")
    drive(s,folder,sig,args.action=="verify")


if __name__=="__main__":
    main()
