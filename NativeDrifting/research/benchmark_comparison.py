"""Run, verify or time the registered cross-task three-way comparison."""
import argparse
from contextlib import redirect_stdout
from itertools import combinations
import io
import sys
import time

import numpy as np
from scipy.stats import t

import run as runner
from collision_study import costs


CARD = "NATIVE-004"
METHODS = ("serial", "single", "direct")
TASKS = ("circle", "noise")
PAIRS = tuple(combinations(METHODS, 2))


def mean_cost(rows):
    bills = [costs(p) for p in rows]
    return {key: float(np.mean([b[key] for b in bills])) for key in bills[0]}


def stats(values, critical):
    x = np.asarray(values)
    mean = x.mean()
    sd = x.std(ddof=1)
    width = critical*sd/np.sqrt(len(x))
    return {"mean":float(mean), "sd":float(sd), "interval":[float(mean-width), float(mean+width)]}


def summarize(grouped, s):
    result = {}
    for task, rows in grouped.items():
        n = len(rows)
        critical = t.ppf(1-s["alpha"]/(2*len(TASKS)*len(PAIRS)), n-1)
        data = {"n": n, "initial_ot": float(np.mean([r["initial"]["ot"] for r in rows])),
                "real_to_real_ot": float(np.mean([r["real_to_real_ot"] for r in rows])),
                "budgets": {}, "attainment": {},
                "mean_simulated_cost_including_boundary_batch": {
                    m: mean_cost([{"train":r["audit"][m]} for r in rows]) for m in METHODS}}
        for index, limit in enumerate(s["budgets"]):
            points = {m: [r["curves"][m][index] for r in rows] for m in METHODS}
            methods = {}
            for m, ps in points.items():
                methods[m] = {"ot": float(np.mean([p["ot"] for p in ps])),
                              "improvement_over_initial": float(np.mean(
                                  [r["initial"]["ot"]-p["ot"] for r,p in zip(rows, ps)])),
                              "mean_absolute_observable_error": float(np.mean(
                                  [abs(p["observable"]-p["target_observable"]) for p in ps])),
                              "worst_unused_fraction": max(1-p["train"]["P"]["copies"]/limit for p in ps),
                              "mean_train_cost": mean_cost(ps)}
            contrasts = {}
            for a,b in PAIRS:
                row = stats([x["ot"]-y["ot"] for x,y in zip(points[a], points[b])], critical)
                lo,hi = row["interval"]
                margin = s["margin"]
                within_budget = max(methods[m]["worst_unused_fraction"] for m in (a,b)) <= s["slack"]
                if not within_budget:
                    verdict = "budget resolution insufficient"
                elif hi < -margin:
                    verdict = f"{a} materially better"
                elif lo > margin:
                    verdict = f"{b} materially better"
                elif -margin < lo and hi < margin:
                    verdict = "practically equivalent"
                else:
                    verdict = "unresolved"
                row["verdict"] = verdict if limit == s["budgets"][-1] else "descriptive"
                contrasts[f"{a}_minus_{b}"] = row
            data["budgets"][str(limit)] = {"methods":methods, "comparisons":contrasts}
        for m in METHODS:
            traces = [r["curves"][m] for r in rows]
            threshold = s["attainment_ot"][task]
            # Interval-censored reaching cost on a fixed budget grid. A miss
            # contributes the common cap to the restricted resource average.
            hits = [next((p for p in curve if p["ot"] <= threshold), None) for curve in traces]
            data["attainment"][m] = {"threshold":threshold, "hits":sum(p is not None for p in hits),
                "restricted_mean_grid_budget": float(np.mean([p["budget"] if p else s["budgets"][-1] for p in hits])),
                "mean_cost_at_first_observed_hit_among_hits": mean_cost([p for p in hits if p]) if any(hits) else None}
        result[task] = data
    return result


def pilot(protocol, seeds):
    folder = runner.ROOT/"runs"/CARD/"timing"
    folder.mkdir(exist_ok=True, parents=True)
    rows = []
    start = last = time.perf_counter()
    tty = sys.stderr.isatty()
    def progress(stage, final=False):
        nonlocal last
        now = time.perf_counter()
        if not tty and rows and not final and now-last < 30:
            return
        elapsed = now-start
        total = 2*seeds
        eta = f" ETA {elapsed*(total-len(rows))/len(rows):.1f}s" if rows and len(rows)<total else ""
        msg = f"pilot {stage} {len(rows)}/{total}  {elapsed:.1f}s{eta}"
        print(("\r"+msg.ljust(82)) if tty else msg, file=sys.stderr,
              end="" if tty and not final else "\n", flush=True)
        last = now
    progress("start")
    try:
        for i in range(seeds):
            for j, task in enumerate(TASKS):
                cell = {"task":task, "seed":805000+1000*j+i, "id":f"pilot-{task}-{i}"}
                before = time.perf_counter()
                obs = runner.evaluate(runner.ROOT/protocol["entry"], protocol, cell)
                duration = time.perf_counter()-before
                if obs["metrics"]["accounting_error"]:
                    raise ValueError("Pilot failed resource or unitarity check")
                rows.append(dict(**cell, seconds=duration, observation=obs))
                progress(task)
    finally:
        progress("complete" if len(rows)==2*seeds else "stopped", True)
    dest = folder/f"pilot-{time.time_ns()}.json"
    inputs = [protocol["entry"], *protocol["inputs"], "research/run.py"]
    runner.publish(dest, {"files":{p:runner.digest((runner.ROOT/p).read_bytes()) for p in inputs},
                          "settings":protocol["settings"], "rows":rows})
    print(dest)
    for task in TASKS:
        subset = [r for r in rows if r["task"] == task]
        print(task, "seconds", [round(r["seconds"], 3) for r in subset])
        if seeds > 1:
            report = summarize({task:[r["observation"] for r in subset]}, protocol["settings"])[task]
            print("paired SDs", {k:round(v["sd"], 5) for k,v in report["budgets"][str(protocol["settings"]["budgets"][-1])]["comparisons"].items()})


def study(action, protocol):
    output = io.StringIO()
    verify = action == "verify"
    with redirect_stdout(output):
        args = argparse.Namespace(card=CARD, verify=verify, replay=False, confirm=True)
        if runner.run(args):
            raise ValueError("Accounting or unitarity check failed")
    folder = runner.ROOT/output.getvalue().split()[0]
    # Re-read and verify the full signature, checksums, and verdicts after training.
    if not verify:
        args.verify = True
        with redirect_stdout(io.StringIO()):
            if runner.run(args):
                raise ValueError("Receipt verification failed")
    grouped = {task:[] for task in TASKS}
    for cell in protocol["cells"]:
        receipt = runner.read(folder/("cell-"+cell["id"]+".json"))
        grouped[cell["task"]].append(receipt["body"]["observation"])
    report = summarize(grouped, protocol["settings"])
    dest = folder/"comparison.json"
    if verify:
        if runner.read(dest) != report:
            raise ValueError("Report differs from verified receipts")
    else:
        runner.publish(dest, report)
    for task, data in report.items():
        primary = data["budgets"][str(protocol["settings"]["budgets"][-1])]
        print(task, f"n={data['n']}", {m:round(p["ot"],5) for m,p in primary["methods"].items()})
        for name, c in primary["comparisons"].items():
            print(f"  {name}: {c['mean']:+.5f} {c['interval']}  {c['verdict']}")
    print(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pilot","run","verify"))
    parser.add_argument("--pilot-pairs", type=int, default=4, choices=range(1,17), metavar="1..16")
    args = parser.parse_args()
    protocol = runner.read(runner.ROOT/f"research/protocols/{CARD}.json")
    if args.action == "pilot":
        pilot(protocol, args.pilot_pairs)
    else:
        study(args.action, protocol)
