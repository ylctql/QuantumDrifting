"""Pilot or run the four-benchmark comparison and its two six-state controls."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from itertools import combinations
import os
from pathlib import Path
import sys
import time

# The outer scheduler runs four independent cells. Avoid nested BLAS pools.
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.stats import chi2, nct, t
from importlib.metadata import version
import run as io
from collision_study import costs

ROOT = io.ROOT
CARD = "NATIVE-005"
TASKS = ("circle","noise","ntangled","vqe","six22","six45")
ARMS = ("serial","single","direct")
PAIRS = tuple(combinations(ARMS,2))
ENTRY = "experiments/suite_cell.py"
DATA = "runs/NATIVE-005/sources/"
INPUTS = [ENTRY,"experiments/suite_sources.py","experiments/benchmark_collisions.py",
          "experiments/collision_sampling.py","experiments/collision_training.py",
          "research/notes/2026-12-08-quddpm/bench_data.py","research/run.py"]
SPEC = "research/protocols/NATIVE-005.json"
PLAN = ROOT/"runs"/CARD/"design.json"


def seed_for(stage,task,i):
    # Matched Monte Carlo streams for the two rotations of the six-state test.
    index = min(TASKS.index(task),4)
    return (32100000 if stage=="pilot" else 65100000) + index*100000+i


def signature(task,s):
    files = list(INPUTS)
    if task=="ntangled":
        files.extend(DATA+f"hwe_3q_ps_{i}_3_weights.npy" for i in (5,25))
    elif task=="vqe":
        files.extend([DATA+"vqe4.npz",DATA+"provenance.json","research/prepare_suite_data.py"])
    elif task.startswith("six"):
        files.append("experiments/frozen_readout.py")
    return io.digest(io.canonical({"settings":s,"files":{f:io.digest((ROOT/f).read_bytes()) for f in files},
             "python":sys.version.split()[0],"numpy":version("numpy"),"scipy":version("scipy")}))


def receipt(path,cell,sig):
    r = io.read(path)
    b = r["body"]
    if (io.digest(io.canonical(b))!=r["sha256"] or b["cell"]!=cell or b["signature"]!=sig
            or b["observation"]["metrics"]["accounting_error"] or r["seconds"]<=0):
        raise ValueError(f"Invalid receipt {path}")
    return r


def run_cells(stage,counts,s,workers,verify=False,formal_id=None):
    tasks = list(counts)
    sigs = {task:signature(task,s) for task in tasks}
    folder = ROOT/"runs"/CARD/stage
    if formal_id:
        folder = folder/formal_id
    folder.mkdir(parents=True,exist_ok=True)
    jobs = []
    for i in range(max(counts.values())):
        for task in tasks:
            if i>=counts[task]:
                continue
            cell = dict(id=f"{task}-{i+1:04d}",seed=seed_for(stage,task,i),task=task,stage=stage)
            jobs.append((cell,folder/(cell["id"]+"-"+sigs[task][:12]+".json")))
    records = {task:[] for task in tasks}
    todo = []
    for cell,path in jobs:
        if path.exists():
            records[cell["task"]].append(receipt(path,cell,sigs[cell["task"]]))
        elif verify:
            raise ValueError(f"Missing receipt {path}")
        else:
            todo.append((cell,path))
    total = len(jobs)
    completed = initial = total-len(todo)
    start = last = time.monotonic()
    tty = sys.stderr.isatty()
    def display(status,force=False):
        nonlocal last
        now = time.monotonic()
        if not force and now-last < (.5 if tty else 30):
            return
        elapsed = now-start
        eta = ""
        if completed>initial and completed<total:
            eta = f" ETA {elapsed*(total-completed)/(completed-initial)/60:.1f} min"
        msg = f"{stage} {status}  {completed}/{total}  {elapsed:.0f}s{eta}"
        print(("\r"+msg.ljust(90)) if tty else msg,file=sys.stderr,
              end="" if tty and status not in ("complete","stopped") else "\n",flush=True)
        last = now
    def execute(job):
        cell,path = job
        tick = time.perf_counter()
        entry = "experiments/frozen_readout.py" if cell["task"].startswith("six") else ENTRY
        obs = io.evaluate(ROOT/entry,{"settings":s,"timeout_seconds":300},cell)
        if obs["metrics"]["accounting_error"]:
            raise ValueError(f"Accounting failed for {cell['id']}")
        b = {"signature":sigs[cell["task"]],"cell":cell,"observation":obs}
        # Two simultaneous launchers may finish the same cell. Only the
        # observation is deterministic; use the winning writer's elapsed time.
        data = {"body":b,"sha256":io.digest(io.canonical(b)),"seconds":time.perf_counter()-tick}
        try:
            io.publish(path,data)
        except ValueError:
            if receipt(path,cell,sigs[cell["task"]])["body"]!=b:
                raise
        return cell["task"],receipt(path,cell,sigs[cell["task"]])
    display("start",True)
    executor = ThreadPoolExecutor(workers)
    pending = set()
    itr = iter(todo)
    try:
        for job in itr:
            pending.add(executor.submit(execute,job))
            if len(pending)==workers:
                break
        while pending:
            done,pending = wait(pending,timeout=1,return_when=FIRST_COMPLETED)
            for future in done:
                task,r = future.result()
                records[task].append(r)
                completed += 1
                job = next(itr,None)
                if job:
                    pending.add(executor.submit(execute,job))
            display(task if done else "running")
        display("complete",True)
    except BaseException:
        display("stopped",True)
        raise
    finally:
        executor.shutdown(wait=True,cancel_futures=True)
    for rows in records.values():
        rows.sort(key=lambda r:r["body"]["cell"]["seed"])
    return records,folder


def contrast_sd(rows):
    scores = np.array([[r["body"]["observation"]["curves"][m][-1]["ot"] for m in ARMS] for r in rows])
    return max(float(np.std(scores[:,i]-scores[:,j],ddof=1)) for i,j in combinations(range(3),2))


def allocation(sd,n0,mechanism):
    upper = max(sd,1e-8)*np.sqrt((n0-1)/chi2.ppf(.2,n0-1))
    for n in range(16,10000):
        family = 6 if mechanism else 12
        cut = t.ppf(1-.05/(2*family),n-1)
        if mechanism:
            ok = n>=100 and cut*upper/np.sqrt(n)<=.015
        else:
            ok = nct.sf(cut,n-1,np.sqrt(n)*.015/upper)>=1-.2/family
        if ok:
            return 8*((n+7)//8),float(upper)
    raise ValueError("Pilot implies more than 9999 repetitions per task")


def design(records,s,workers):
    plan = {"workers":workers,"tasks":{}}
    for task,rows in records.items():
        n0 = len(rows)
        sd = contrast_sd(rows)
        n,upper = allocation(sd,n0,task.startswith("six"))
        readout_n = None
        if task.startswith("six"):
            frozen = [r["body"]["observation"]["frozen_measurements"] for r in rows]
            sigma = max(np.sqrt(np.mean([v["arms"][m]["variance_per_shot"]/v["shots_per_arm"]
                                          for v in frozen])) for m in ARMS)
            for readout_n in range(16,10000):
                crit = t.ppf(1-.05/12,readout_n-1)
                if task=="six22":
                    enough = nct.sf(crit,readout_n-1,np.sqrt(readout_n)*abs(frozen[0]["direct_oracle"])/sigma)>=.9
                else:
                    enough = crit*sigma/np.sqrt(readout_n)<=.01
                if enough:
                    break
            n = max(n,8*((readout_n+7)//8))
        times = [r["seconds"] for r in rows]
        plan["tasks"][task] = {"pilot_pairs":n0,"sigma_max":sd,"sigma_planning":upper,"n":n,
           "readout_minimum":readout_n,
           "mean_service_seconds":float(np.mean(times)),"pilot_time_range":[min(times),max(times)],
           "training_signature":signature(task,s),"pilot_digests":[r["sha256"] for r in rows]}
    n_six = max(plan["tasks"][x]["n"] for x in ("six22","six45"))
    for task in ("six22","six45"):
        plan["tasks"][task]["n"] = n_six
    plan["wall_minutes"] = sum(x["n"]*x["mean_service_seconds"] for x in plan["tasks"].values())/workers/60
    return plan


def interval(values,family):
    values = np.asarray(values)
    mu = float(values.mean())
    half = float(t.ppf(1-.05/(2*family),len(values)-1)*values.std(ddof=1)/np.sqrt(len(values)))
    return {"mean":mu,"interval":[mu-half,mu+half]}


def mean_bill(points):
    bills = [costs(p) for p in points]
    return {k:float(np.mean([v[k] for v in bills])) for k in bills[0]}


def summarize(records,s):
    report = {}
    thresholds = {"circle":.12,"noise":.30,"ntangled":.65,"vqe":.80}
    for task,rows in records.items():
        six = task.startswith("six")
        obs = [r["body"]["observation"] for r in rows]
        data = {"n":len(rows),"initial_ot":float(np.mean([o["initial"]["ot"] for o in obs])),
                "real_to_real_ot":float(np.mean([o["real_to_real_ot"] for o in obs])),
                "budgets":{},"attainment":{}}
        if "offline_12_state_ot" in obs[0]:
            data["offline_12_state_ot"] = float(np.mean([o["offline_12_state_ot"] for o in obs]))
        for i,limit in enumerate(s["budgets"]):
            pts = {m:[o["curves"][m][i] for o in obs] for m in ARMS}
            block = {"methods":{},"comparisons":{}}
            for m,ps in pts.items():
                metrics = {key:float(np.mean([p[key] for p in ps])) for key in ps[0]
                           if key not in ("train","budget")}
                metrics["mean_train_cost"] = mean_bill(ps)
                metrics["worst_unspent_fraction"] = max(1-p["train"]["P"]["copies"]/limit for p in ps)
                block["methods"][m] = metrics
            for a,b in PAIRS:
                row = interval([x["ot"]-y["ot"] for x,y in zip(pts[a],pts[b])],6 if six else 12)
                lo,hi = row["interval"]
                if i<len(s["budgets"])-1 or six:
                    verdict = "diagnostic"
                elif max(block["methods"][m]["worst_unspent_fraction"] for m in (a,b))>s["slack"]:
                    verdict = "budget resolution insufficient"
                elif hi < -s["margin"]:
                    verdict = f"{a} materially better"
                elif lo > s["margin"]:
                    verdict = f"{b} materially better"
                elif lo > -s["margin"] and hi < s["margin"]:
                    verdict = "practically equivalent"
                else:
                    verdict = "unresolved"
                block["comparisons"][a+"_minus_"+b] = dict(row,verdict=verdict)
            data["budgets"][str(limit)] = block
        data["mean_simulator_cost_including_crossing_batch"] = {
            m:mean_bill([{"train":o["audit"][m]} for o in obs]) for m in ARMS}
        if six:
            data["analytic_max_tangent_by_arm"] = obs[0]["frozen_tangent_max_hs"]
            frozen = [o["frozen_measurements"] for o in obs]
            truth = frozen[0]["direct_oracle"]
            data["frozen_oracle_component"] = truth
            data["frozen_readout"] = {}
            for m in ARMS:
                ps = [r["arms"][m] for r in frozen]
                est = np.array([p["estimate"] for p in ps])
                data["frozen_readout"][m] = dict(interval(est,6),
                    rmse_to_direct_oracle=float(np.sqrt(np.mean((est-truth)**2))),
                    mean_cost=mean_bill(ps),
                    shot_variance=float(np.mean([p["variance_per_shot"] for p in ps])))
        else:
            for m in ARMS:
                hits = [next((p for p in o["curves"][m] if p["ot"]<=thresholds[task]),None) for o in obs]
                data["attainment"][m] = {"threshold":thresholds[task],"hits":sum(p is not None for p in hits),
                    "restricted_mean_grid_budget":float(np.mean([p["budget"] if p else s["budgets"][-1] for p in hits])),
                    "mean_cost_among_hits":mean_bill([p for p in hits if p]) if any(hits) else None}
        report[task] = data
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("pilot","run","verify"))
    action = parser.parse_args().action
    spec = io.read(ROOT/SPEC)
    s,workers = spec["settings"],spec["workers"]
    if action=="pilot":
        rows,_ = run_cells("pilot",dict.fromkeys(TASKS,spec["pilot_pairs"]),s,workers)
        plan = design(rows,s,workers)
        io.publish(PLAN,plan)
        for task,d in plan["tasks"].items():
            print(task,d["n"],f"{d['mean_service_seconds']:.2f}s/pair")
        print(f"Estimated {plan['wall_minutes']:.1f} min with {workers} workers")
        return
    plan = io.read(PLAN)
    for task in TASKS:
        if signature(task,s)!=plan["tasks"][task]["training_signature"]:
            raise ValueError(f"Training code or offline data have changed for {task}")
    counts = {task:plan["tasks"][task]["n"] for task in TASKS}
    manifest = {"plan":io.digest(PLAN.read_bytes()), "inputs":{name:io.digest((ROOT/name).read_bytes())
                for name in (SPEC,"research/cards/NATIVE-005.md","research/four_benchmarks.py",
                             "research/collision_study.py")}, "counts":counts}
    ident = io.digest(io.canonical(manifest))[:16]
    folder = ROOT/"runs"/CARD/"confirm"/ident
    if action=="run":
        folder.mkdir(parents=True,exist_ok=True)
        io.publish(folder/"manifest.json",manifest)
        run_cells("confirm",counts,s,workers,formal_id=ident)
    if io.read(folder/"manifest.json")!=manifest:
        raise ValueError("Manifest mismatch")
    print("Verifying receipts and computing paired intervals",file=sys.stderr,flush=True)
    rows,_ = run_cells("confirm",counts,s,workers,verify=True,formal_id=ident)
    report = summarize(rows,s)
    dest = folder/"comparison.json"
    if action=="verify":
        if report!=io.read(dest):
            raise ValueError("Report differs from verified receipts")
    else:
        io.publish(dest,report)
    for task,data in report.items():
        block = data["budgets"][str(s["budgets"][-1])]
        print(task,data["n"],{m:round(p["ot"],5) for m,p in block["methods"].items()})
        for pair,result in block["comparisons"].items():
            print(" ",pair,result["interval"],result["verdict"])
    print(dest)


if __name__ == "__main__":
    main()
