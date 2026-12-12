"""Plan, confirm or verify the paired finite-copy latent-mass experiment."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from importlib.metadata import version
import os
from pathlib import Path
import sys
import time

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from scipy.stats import chi2, nct, t
import run as io

ROOT = io.ROOT
sys.path.insert(0, str(ROOT / "experiments"))
from branch_mass import ARMS, evaluate

SPEC = "research/protocols/NATIVE-006.json"
INPUTS = (SPEC, "research/cards/NATIVE-006.md", "research/branch_mass_study.py", "research/run.py",
          "experiments/branch_mass.py", "experiments/benchmark_collisions.py",
          "experiments/collision_sampling.py", "experiments/collision_training.py",
          "experiments/suite_sources.py", "research/notes/2026-12-08-quddpm/bench_data.py")


def manifest():
    return {"files": {p: io.digest((ROOT/p).read_bytes()) for p in INPUTS},
            "python": sys.version.split()[0], "numpy": version("numpy"), "scipy": version("scipy")}


def receipt(path, key, signature):
    r = io.read(path)
    body = r["body"]
    if (body["key"] != list(key) or body["signature"] != signature or
            r["sha256"] != io.digest(io.canonical(body)) or not r["seconds"] > 0):
        raise ValueError(f"Invalid receipt {path}")
    return r


def execute(s, key, signature, path):
    start = time.perf_counter()
    observation = evaluate(s, *key)
    for arm, row in observation["arms"].items():
        for bill in [p["bill"] for p in row["curve"]] + [row["executed"]]:
            for b in (bill["P"], bill["Q"]):
                if not (b["copies"] == b["tests"] + b["anchors"] and
                        b["candidates"] == b["passes"] + b["rejected"] and
                        b["first_passes"] <= b["passes"] and b["first_trials"] <= b["candidates"] and
                        b["anchors"] == (0 if arm == "mass" else b["passes"])):
                    raise ValueError(f"Copy accounting failed in {key}")
        if any(p["bill"]["copies"] > p["budget"] for p in row["curve"]):
            raise ValueError(f"Unfunded update in {key}")
    body = {"key": list(key), "signature": signature, "observation": observation}
    r = {"body": body, "sha256": io.digest(io.canonical(body)), "seconds": time.perf_counter()-start}
    try:
        io.publish(path, r)
    except ValueError:
        # Concurrent launchers may differ only in elapsed time.
        if receipt(path, key, signature)["body"] != body:
            raise
    return receipt(path, key, signature)


def collect(folder, stage, counts, s, signature, verify=False):
    dest = folder/stage
    if not verify:
        dest.mkdir(exist_ok=True)
    jobs = [(stage, task, i) for i in range(max(counts.values())) for task in counts if i < counts[task]]
    def file(key):
        return dest/f"{key[1]}-{key[2]:04d}.json"
    records = {}
    todo = []
    for key in jobs:
        if verify or file(key).exists():
            records[key] = receipt(file(key), key, signature)
        else:
            todo.append(key)
    initial = len(records)
    start = time.monotonic()
    last = start
    tty = sys.stderr.isatty()
    def progress(status, force=False, final=False):
        nonlocal last
        now = time.monotonic()
        if not force and now-last < (.5 if tty else 30):
            return
        elapsed = now-start
        done = len(records)
        eta = ""
        if initial < done < len(jobs):
            eta = f"  ETA {elapsed*(len(jobs)-done)/(done-initial):.0f}s"
        msg = f"{stage} {status}  {done}/{len(jobs)}  {elapsed:.1f}s{eta}"
        print(("\r"+msg.ljust(80)) if tty else msg, file=sys.stderr,
              end="" if tty and not final else "\n", flush=True)
        last = now
    progress("verified" if verify else "start", True, not todo)
    if todo:
        pool = ProcessPoolExecutor(max_workers=s["workers"])
        pending = {}
        remaining = iter(todo)
        def submit():
            key = next(remaining, None)
            if key is not None:
                pending[pool.submit(execute, s, key, signature, file(key))] = key
        try:
            for _ in range(min(len(todo), s["workers"])):
                submit()
            while pending:
                done, _ = wait(pending, timeout=.5, return_when=FIRST_COMPLETED)
                for future in done:
                    key = pending.pop(future)
                    records[key] = future.result()
                    submit()
                progress("running")
            progress("complete", True, True)
        except BaseException:
            progress("stopped", True, True)
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
    return {task: [records[k] for k in jobs if k[1] == task] for task in counts}


def differences(rows, c):
    task_arms = [r["body"]["observation"]["arms"] for r in rows]
    return np.array([a[c["baseline"]]["curve"][-1]["scores"][c["metric"]] -
                     a["joint"]["curve"][-1]["scores"][c["metric"]] for a in task_arms])


def design(s, records):
    k = len(s["contrasts"])
    n0 = s["pilot_pairs"]
    n = np.arange(s["min_pairs"], s["max_pairs"] + 1)
    critical = t.ppf(1 - s["family_alpha"]/(2*k), n-1)
    plan = {"tasks": {}, "contrasts": []}
    seconds = 0
    for task, rows in records.items():
        count = s["min_pairs"]
        for c in (c for c in s["contrasts"] if c["task"] == task):
            sd = float(differences(rows, c).std(ddof=1))
            upper = max(sd, 1e-10) * np.sqrt((n0-1)/chi2.ppf(1-s["sd_upper_confidence"], n0-1))
            power = nct.sf(critical, n-1, np.sqrt(n)*c["gap"]/upper)
            half = critical * upper / np.sqrt(n)
            feasible = np.flatnonzero((power >= 1-s["family_beta"]/k) & (half <= abs(c["margin"])/2))
            idx = int(feasible[0]) if feasible.size else len(n)-1
            count = max(count, int(n[idx]))
            plan["contrasts"].append(dict(c, required_or_cap=int(n[idx]), capped=not bool(feasible.size),
                 pilot_sd=sd, upper_sd=float(upper), planned_power=float(power[idx]), halfwidth=float(half[idx])))
        mean = float(np.mean([r["seconds"] for r in rows]))
        seconds += count*mean
        plan["tasks"][task] = {"pairs": count, "pilot_seconds_per_pair": mean,
                               "pilot_receipts": [r["sha256"] for r in rows]}
    plan["worker_seconds"] = seconds
    plan["wall_minutes"] = seconds/(60*s["workers"])
    return plan


def summarize(s, records):
    report = {"contrasts": [], "tasks": {}}
    for c in s["contrasts"]:
        rows = records[c["task"]]
        diff = differences(rows, c)
        mean = float(diff.mean())
        half = float(t.ppf(1-s["family_alpha"]/(2*len(s["contrasts"])), len(diff)-1) *
                     diff.std(ddof=1)/np.sqrt(len(diff)))
        lo, hi = mean-half, mean+half
        decision = "supported" if lo > c["margin"] else "unsupported" if hi < c["margin"] else "unresolved"
        for r in rows:
            for a in (c["baseline"], "joint"):
                end = r["body"]["observation"]["arms"][a]["curve"][-1]
                if end["bill"]["copies"] < .95 * end["budget"]:
                    decision = "insufficient budget resolution"
        report["contrasts"].append(dict(c, mean=mean, interval=[lo, hi], decision=decision,
                                       achieved_halfwidth=half, pairs=len(diff)))

    for task, rows in records.items():
        obs = [r["body"]["observation"] for r in rows]
        limits = s["tasks"][task]["targets"]
        def means(items):
            return {m: float(np.mean([row[m] for row in items])) for m in items[0]}
        data = {"pairs": len(rows), "initial": means([r["initial"] for r in obs]), "arms": {}}
        if "basis_count" in obs[0]:
            data["basis_count"] = {"P_copies": s["train_events"], "Q_copies": 0,
                "scores": means([r["basis_count"]["scores"] for r in obs])}
        for a in ARMS:
            curves = [r["arms"][a]["curve"] for r in obs]
            budgets = []
            for points in zip(*curves):
                budgets.append({"limit": points[0]["budget"], "scores": means([p["scores"] for p in points]),
                                "mean_side_cost": {side: means([p["bill"][side] for p in points])
                                                   for side in ("P", "Q")}})
            attainment = {}
            for test in (*limits, "both"):
                hits = []
                for r, curve in zip(obs, curves):
                    path = [(0, r["initial"])] + [(p["bill"]["copies"], p["scores"]) for p in curve]
                    metrics = limits if test == "both" else (test,)
                    hit = next((copies for copies, scores in path if all(scores[m] <= limits[m]
                                for m in metrics)), None)
                    if hit is not None:
                        hits.append(hit)
                # Median with failures right-censored beyond the final grid point.
                rank = (len(rows)+1)//2
                attainment[test] = {"hits": len(hits), "total": len(rows),
                    "median_first_observed_copies": sorted(hits)[rank-1] if len(hits) >= rank else None}
            data["arms"][a] = {"budgets": budgets, "first_threshold": attainment,
                "mean_executed_copies": float(np.mean([r["arms"][a]["executed"]["copies"] for r in obs]))}
        report["tasks"][task] = data
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pilot", "confirm", "verify"))
    action = parser.parse_args().action
    s = io.read(ROOT/SPEC)
    inputs = manifest()
    signature = io.digest(io.canonical(inputs))
    folder = ROOT/"runs"/s["card"]/signature[:16]
    verify = action == "verify"
    if verify:
        if io.read(folder/"manifest.json") != inputs:
            raise ValueError("Manifest differs")
    else:
        folder.mkdir(parents=True, exist_ok=True)
        io.publish(folder/"manifest.json", inputs)
    pilot = collect(folder, "pilot", dict.fromkeys(s["tasks"], s["pilot_pairs"]), s, signature, verify)
    plan = design(s, pilot)
    if verify:
        if io.read(folder/"plan.json") != plan:
            raise ValueError("Pilot plan differs")
    else:
        io.publish(folder/"plan.json", plan)
    counts = {k: v["pairs"] for k, v in plan["tasks"].items()}
    print(f"Confirm {counts}, estimated {plan['wall_minutes']:.1f} min / {s['workers']} workers", flush=True)
    if action == "pilot":
        print(folder/"plan.json")
        return
    collect(folder, "confirm", counts, s, signature, verify)
    rows = collect(folder, "confirm", counts, s, signature, True)
    report = summarize(s, rows)
    dest = folder/"comparison.json"
    if verify:
        if io.read(dest) != report:
            raise ValueError("Report differs from verified receipts")
    else:
        io.publish(dest, report)
    for c in report["contrasts"]:
        print(c["task"], c["baseline"], c["metric"], c["interval"], c["decision"])
    print(dest)


if __name__ == "__main__":
    main()
