"""NATIVE-011: calibrate, extend archived runs, lock settings, then estimate paired sample sizes."""
import argparse
from collections import defaultdict
from importlib.metadata import version
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

for library in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[library] = "1"

import numpy as np
from scipy.stats import chi2

import run as io
from distillation_scale_report import interval, required
sys.path.insert(0, str(io.ROOT/"experiments"))
from distill_pilot import fit_methods

SPEC = "research/protocols/NATIVE-011.json"
KEYS = ("q2-k1","q3-k1","q2-k4","q3-k4")


def seeds(spec, stage, key, count):
    first = spec[stage+"_seed_base"] + 100*KEYS.index(key)
    return range(first, first+count)


def make_job(stage, key, seed, restart, settings, schedules, candidate=0):
    return dict(stage=stage, condition=key, teacher=seed, restart=restart, candidate=candidate,
                settings=settings, schedules=schedules)


def identity(job):
    return {k:job[k] for k in ("stage","condition","teacher","restart","candidate")}


def stem(job):
    return "{condition}-{teacher}-{restart}-{candidate}".format(**job)


def worker(job):
    start = time.perf_counter()
    key = job["condition"]
    methods = fit_methods(int(key[1]),int(key[-1]),job["teacher"],job["restart"],
                          job["settings"],job["schedules"])
    return stem(job), methods, time.perf_counter()-start


def inputs(spec):
    parent = io.read(io.ROOT/spec["parent_protocol"])
    archive = {}
    for key in ("q2-k4","q3-k4"):
        r = io.read(io.ROOT/spec["archive"]/f"cell-{key}.json")
        if io.digest(io.canonical(r["body"])) != r["sha256"] or not r["body"]["passed"]:
            raise ValueError(f"Invalid archived receipt: {key}")
        archive[key] = r["body"]["observation"]
    return parent, archive


def settings(spec, parent, key):
    base = spec["base_reads"]
    limits = [base//4,base] if key.endswith("1") else [int(base*m) for m in spec["ensemble_multipliers"]]
    return dict(parent["settings"], base_reads=base, readout_budgets=limits)


def constant(rates):
    return {m:dict(rate=rate,decay=False) for m,rate in rates.items()}


def upfront(spec, parent, archive):
    tune, extend = [], []
    for i in range(spec["tuning_teachers"]):
        for j, candidate in enumerate(spec["single_schedules"]):
            for key in KEYS[:2]:
                teacher = seeds(spec,"tuning",key,spec["tuning_teachers"])[i]
                schedules = dict.fromkeys(parent["settings"]["unitary_arms"],candidate)
                tune.append(make_job("tune",key,teacher,0,settings(spec,parent,key),schedules,j))
    for cell in parent["cells"]:
        key = cell["id"]
        if key in archive:
            for teacher in cell["validation_seeds"]:
                for restart in range(spec["paired_restarts"]):
                    extend.append(make_job("extend",key,teacher,restart,settings(spec,parent,key),
                                           constant(archive[key]["selected_rates"])))
    return tune, extend


def pilot_jobs(spec, parent, schedules):
    return [make_job("pilot",key,seeds(spec,"pilot",key,spec["pilot_teachers"])[i],r,
                     settings(spec,parent,key),schedules[key])
            for i in range(spec["pilot_teachers"]) for r in range(spec["paired_restarts"]) for key in KEYS]


def prefix_points(job, methods, archive):
    old = archive[job["condition"]]["traces"][str(job["teacher"])][str(job["restart"])]
    count = 0
    if set(methods) != set(old):
        raise ValueError("Missing archived method")
    for arm, fit in methods.items():
        snapshots = {p["limit"]:p for p in fit["curve"]}
        for p in old[arm]["curve"]:
            if snapshots.get(p["limit"]) != p:
                raise ValueError(f"Historical trajectory differs: {stem(job)} {arm} {p['limit']}")
            count += 1
        if fit["secondary"] != old[arm]["secondary"]:
            raise ValueError("Historical auxiliary resource cutoff differs")
    return count


def collect(jobs, workers, archive=None, folder=None, signature=None, verify=False):
    stage = jobs[0]["stage"]
    dest = folder/stage if folder is not None else None
    if dest is not None and not verify:
        dest.mkdir(exist_ok=True)
    by_name = {stem(j):j for j in jobs}
    if len(by_name) != len(jobs):
        raise ValueError("Duplicate job")
    records, todo, seconds = {}, [], defaultdict(list)
    for name, j in by_name.items():
        path = dest/(name+".json") if dest is not None else None
        if path is not None and (verify or path.exists()):
            r = io.read(path)
            b = r["body"]
            if (r["sha256"] != io.digest(io.canonical(b)) or b["signature"] != signature
                    or b["job"] != identity(j) or set(b["methods"]) != set(j["schedules"])):
                raise ValueError(f"Invalid receipt: {path}")
            if stage == "extend":
                prefix_points(j,b["methods"],archive)
            records[name] = b["methods"]
        else:
            todo.append(j)
    timing_file = io.ROOT/"research/notes/NATIVE-011-timing.json"
    reference = io.read(timing_file)["observations_seconds"] if stage != "timing" and timing_file.is_file() else {}
    start = last = time.perf_counter()
    tty = sys.stderr.isatty()
    queued = {stem(j) for j in todo}

    def progress(state, final=False, force=False):
        nonlocal last
        now = time.perf_counter()
        if not (final or force) and now-last < (.4 if tty else 30):
            return
        last = now
        groups = [by_name[name]["condition"] for name in queued]
        eta = ""
        if groups and all(seconds.get(k) or reference.get(k) for k in set(groups)):
            estimate = sum(np.mean(seconds.get(k) or reference[k])*groups.count(k) for k in set(groups))/min(workers,len(groups))
            eta = f"  ETA ~{estimate/60:.1f} min"
        msg = f"{stage} {state}  {len(records)}/{len(jobs)}  {(now-start):.1f}s{eta}"
        print(("\r"+msg.ljust(84)) if tty else msg, file=sys.stderr, flush=True,
              end="" if tty and not final else "\n")

    progress("verified" if verify else ("cached" if not todo else "running"),not todo,True)
    if todo:
        pool = mp.get_context("spawn").Pool(min(workers,len(todo)))
        try:
            stream = pool.imap_unordered(worker,todo,chunksize=1)
            while queued:
                try:
                    name, methods, duration = stream.next(timeout=.4)
                except mp.TimeoutError:
                    progress("running")
                    continue
                job = by_name[name]
                if stage == "extend":
                    prefix_points(job,methods,archive)
                if dest is not None:
                    b = dict(job=identity(job),signature=signature,methods=methods)
                    io.publish(dest/(name+".json"),dict(body=b,sha256=io.digest(io.canonical(b))))
                records[name] = methods
                seconds[job["condition"]].append(duration)
                queued.remove(name)
                progress("running")
            pool.close()
            pool.join()
            progress("complete",True)
        except BaseException:
            pool.terminate()
            pool.join()
            progress("interrupted/failed",True)
            raise
    return records, seconds


def benchmark(spec, parent, archive):
    # Each timing job trains all arms for a single off-protocol teacher at the actual cap.
    samples = []
    for i in range(3):
        for key in KEYS:
            if key in archive:
                schedules = constant(archive[key]["selected_rates"])
            else:
                schedules = {m:dict(rate=.03,decay=bool(i%2)) for m in parent["settings"]["unitary_arms"]}
            samples.append(make_job("timing",key,seeds(spec,"timing",key,3)[i],0,
                                    settings(spec,parent,key),schedules))
    tick = time.perf_counter()
    _, durations = collect(samples,spec["workers"])
    wall = time.perf_counter()-tick
    tune, extend = upfront(spec,parent,archive)
    stage_counts = {"tune":tune, "extend":extend,
                    "pilot":pilot_jobs(spec,parent,{k:{} for k in KEYS})}
    estimates = {stage:sum(np.mean(durations[j["condition"]]) for j in jobs)/spec["workers"]/60
                 for stage,jobs in stage_counts.items()}
    return dict(workers=spec["workers"], observations_seconds=durations, benchmark_seconds=wall,
                estimated_minutes=estimates, total_minutes=sum(estimates.values()),
                total_fits=sum(len(j["schedules"]) for j in tune+extend)
                    +spec["pilot_teachers"]*spec["paired_restarts"]*sum(
                        len(parent["settings"]["unitary_arms" if k.endswith("1") else "ensemble_arms"]) for k in KEYS))


def lock_config(spec, tune, records, extend, archive):
    schedules, scores = {}, {}
    for key in KEYS[:2]:
        selected = [j for j in tune if j["condition"] == key]
        schedules[key], scores[key] = {}, {}
        for arm in selected[0]["schedules"]:
            by_candidate = []
            for i in range(len(spec["single_schedules"])):
                values = [records[stem(j)][arm]["curve"][-1]["process_ot"] for j in selected if j["candidate"]==i]
                if len(values) != spec["tuning_teachers"]:
                    raise ValueError("Incomplete tuning panel")
                by_candidate.append(float(np.mean(values)))
            scores[key][arm] = by_candidate
            schedules[key][arm] = spec["single_schedules"][int(np.argmin(by_candidate))]
    schedules.update({key:constant(data["selected_rates"]) for key,data in archive.items()})
    return dict(schedules=schedules, single_candidate_order=spec["single_schedules"], tuning_mean=scores,
                tuning_teachers={k:list(seeds(spec,"tuning",k,spec["tuning_teachers"])) for k in KEYS[:2]},
                verified_prefix_points=sum(len(archive[j["condition"]]["traces"][str(j["teacher"])][
                    str(j["restart"])][arm]["curve"]) for j in extend for arm in j["schedules"]),
                primary_budget=spec["base_reads"], ensemble_final=spec["base_reads"]*16)


def grouped(jobs, records, key):
    order = sorted({j["teacher"] for j in jobs if j["condition"]==key})
    grouped_rows = defaultdict(list)
    for j in sorted((j for j in jobs if j["condition"]==key), key=lambda j:j["restart"]):
        grouped_rows[j["teacher"]].append(records[stem(j)])
    return order, [grouped_rows[teacher] for teacher in order]


def values(rows, arm, i):
    return np.array([[run[arm]["curve"][i]["process_ot"] for run in group] for group in rows])


def convergence(spec, jobs, records):
    out = {}
    for key in KEYS[2:]:
        teachers, rows = grouped(jobs,records,key)
        if not all(len(r)==spec["paired_restarts"] for r in rows):
            raise ValueError("Incomplete paired seeds")
        out[key] = dict(teachers=teachers,methods={})
        for arm in rows[0][0]:
            checkpoints = rows[0][0][arm]["curve"]
            errors = {p["limit"]:values(rows,arm,i) for i,p in enumerate(checkpoints)}
            b = spec["base_reads"]
            gains = []
            for lower,upper in ((4*b,8*b),(8*b,16*b)):
                per_teacher = (errors[lower]-errors[upper]).mean(axis=1)
                ci = interval(per_teacher,spec["family_alpha"],20)
                gains.append(dict(ci, lower_budget=lower, upper_budget=upper,
                                  inside=ci["low"] >= -spec["margin"] and ci["high"]<=spec["margin"]))
            out[key]["methods"][arm] = dict(mean_error={str(k):float(v.mean()) for k,v in errors.items()},
                                            gains=gains, plateau=all(g["inside"] for g in gains))
    return out


def allocation(spec, d, family):
    teacher_means = d.mean(axis=1)
    ci = interval(teacher_means,spec["family_alpha"],family)
    within = float(d.var(axis=1,ddof=1).mean())
    df = len(d)-1
    upper = ci["sd"]*math.sqrt(df/chi2.ppf(1-spec["sd_upper_confidence"],df))
    estimates = {}
    for name,sd in (("point",ci["sd"]),("upper_sd",upper)):
        n_precision = required(sd,spec["margin"],spec["family_alpha"],family)
        n_power = required(sd,spec["margin"],spec["family_alpha"],family,spec["per_contrast_power"])
        estimates[name] = dict(sd=sd, n_precision=n_precision,n_power=n_power,n=max(n_precision,n_power))
    return dict(difference=ci, paired_by_teacher=d.tolist(),within_sd=math.sqrt(within),
                between_sd=math.sqrt(max(0.,ci["sd"]**2-within/d.shape[1])), estimates=estimates)


def sample_plan(spec, jobs, records):
    out = dict(primary_family=14, ensemble_secondary_family=8, conditions={})
    b = spec["base_reads"]
    for key in KEYS:
        teachers, rows = grouped(jobs,records,key)
        if len(teachers)!=spec["pilot_teachers"] or any(len(r)!=spec["paired_restarts"] for r in rows):
            raise ValueError("Expected full independent pilot")
        block = dict(teachers=teachers, endpoints={}, secondary_resources={})
        out["conditions"][key] = block
        first = rows[0][0]
        for arm in first:
            fits = [run[arm] for group in rows for run in group]
            block["secondary_resources"][arm] = {}
            for axis in ("teacher_forward","logical_cx"):
                pts = [f["secondary"][axis] for f in fits if axis in f["secondary"]]
                block["secondary_resources"][arm][axis] = dict(covered=len(pts),expected=len(fits),
                    mean_error=float(np.mean([p["process_ot"] for p in pts])) if len(pts)==len(fits) else None)
        for limit,family in ([(b,14)] if key.endswith("1") else [(b,14),(16*b,8)]):
            i = [p["limit"] for p in first["qdm"]["curve"]].index(limit)
            ref = values(rows,"qdm",i)
            comparisons = {arm:allocation(spec,ref-values(rows,arm,i),family) for arm in first if arm!="qdm"}
            methods = {}
            for arm in first:
                ps = [run[arm]["curve"][i] for g in rows for run in g]
                methods[arm] = dict(mean_error=float(np.mean([p["process_ot"] for p in ps])),
                    worst_unused_fraction=max(1-p["paid"]["student_inverse"]/limit for p in ps),
                    mean_cost={a:float(np.mean([p["paid"][a] for p in ps])) for a in ps[0]["paid"]})
            block["endpoints"][str(limit)] = dict(methods=methods, contrasts=comparisons,
                planned_new_teachers=max(a["estimates"]["upper_sd"]["n"] for a in comparisons.values()))
    return out


def publish_or_verify(folder, name, payload, verify):
    dest = folder/name
    if verify:
        if io.read(dest) != payload:
            raise ValueError(f"Summary mismatch: {dest}")
    else:
        io.publish(dest,payload)


def drive(spec, parent, archive, folder, signature, verify=False):
    tune, extend = upfront(spec,parent,archive)
    tuned,_ = collect(tune,spec["workers"],folder=folder,signature=signature,verify=verify)
    extended,_ = collect(extend,spec["workers"],archive,folder,signature,verify)
    previous = convergence(spec,extend,extended)
    publish_or_verify(folder,"extension-convergence.json",previous,verify)
    lock = lock_config(spec,tune,tuned,extend,archive)
    lock["experiment_signature"] = signature
    publish_or_verify(folder,"configuration-lock.json",lock,verify)
    # Read back the persisted lock before constructing any independent pilot job.
    frozen = io.read(folder/"configuration-lock.json")
    pilot = pilot_jobs(spec,parent,frozen["schedules"])
    used = {j["teacher"] for j in tune+extend}
    old = {s for c in parent["cells"] for s in c["tuning_seeds"]+c["validation_seeds"]}
    if (used|old) & {j["teacher"] for j in pilot}:
        raise ValueError("Teacher leaked into the variance pilot")
    print(f"Configuration locked. {frozen['verified_prefix_points']} historical checkpoints verified.",flush=True)
    lock_id = io.digest(io.canonical(frozen))
    data,_ = collect(pilot,spec["workers"],folder=folder,signature=lock_id,verify=verify)
    plan = sample_plan(spec,pilot,data)
    plan["configuration_lock_sha256"] = lock_id
    publish_or_verify(folder,"pilot-convergence.json",convergence(spec,pilot,data),verify)
    publish_or_verify(folder,"sample-size-plan.json",plan,verify)
    for key, block in plan["conditions"].items():
        print(key,"planned new teachers by budget",
              {cap:v["planned_new_teachers"] for cap,v in block["endpoints"].items()})
    print(folder/"sample-size-plan.json",flush=True)


def manifest(spec):
    files = [SPEC,"research/cards/NATIVE-011.md","research/distillation_pilot.py","research/run.py",
             "research/distillation_scale_report.py","experiments/distill_cell.py","experiments/distill_pilot.py",
             "experiments/distill_circuits.py",spec["parent_protocol"]]
    files += [spec["archive"]+f"/cell-{key}.json" for key in KEYS[2:]]
    return dict(files={n:io.digest((io.ROOT/n).read_bytes()) for n in files},python=sys.version.split()[0],
                packages={name:version(name) for name in ("scipy","numpy")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("run","verify","time"))
    args = parser.parse_args()
    spec = io.read(io.ROOT/SPEC)
    parent, archive = inputs(spec)
    if args.action=="time":
        result = benchmark(spec,parent,archive)
        print(f"Projected {result['total_minutes']:.1f} min using {spec['workers']} workers.",
              result["estimated_minutes"])
        return
    meta = manifest(spec)
    signature = io.digest(io.canonical(meta))
    folder = io.ROOT/"runs"/spec["card"]/signature[:16]
    verify = args.action=="verify"
    if not verify:
        folder.mkdir(parents=True,exist_ok=True)
    publish_or_verify(folder,"manifest.json",meta,verify)
    drive(spec,parent,archive,folder,signature,verify)


if __name__=="__main__":
    main()

