"""Launch, resume or time the registered three-way comparison from any directory."""
import argparse
import contextlib
import io
from itertools import combinations
from pathlib import Path
import sys
import time

import numpy as np

import run as runner


CARD = "NATIVE-003"
ROOT = runner.ROOT
METHODS = ("serial", "single", "direct")


def costs(point):
    train = point["train"]
    return {"target_copies": train["P"]["copies"], "reference_copies": train["Q"]["copies"],
            "system_preps": train["system_preps"], "partial_swaps": train["partial_swaps"],
            "phase_forward": train["phase_forward"], "phase_inverse": train["phase_inverse"],
            "screen_inverses": train["P"]["screen_inverses"] + train["Q"]["screen_inverses"],
            "readout_inverses": train["readout_inverses"]}


def mean_cost(points):
    rows = [costs(p) for p in points]
    return {key: float(np.mean([r[key] for r in rows])) for key in rows[0]} if rows else None


def comparison(points, bootstrap, budget=None, coverage=None):
    result = {"methods": {}, "paired_rmse_differences": {}}
    for method, rows in points.items():
        train = mean_cost(rows)
        result["methods"][method] = {"mean_rmse": float(np.mean([p["rmse"] for p in rows])),
                                     "mean_step": float(np.mean([p["step"] for p in rows])),
                                     "mean_training_cost": train}
        if budget is not None:
            result["methods"][method].update(sources_reaching_budget=coverage[method],
                                              mean_unused_target_copies=budget-train["target_copies"])
    for first, second in combinations(("single", "serial", "direct"), 2):
        diff = np.array([a["rmse"]-b["rmse"] for a, b in zip(points[first], points[second])])
        low, high = np.quantile(diff[bootstrap].mean(axis=1), [0.025, 0.975])
        covered = budget is None or min(coverage[first], coverage[second]) == len(diff)
        result["paired_rmse_differences"][f"{first}_minus_{second}"] = {
            "mean": float(diff.mean()), "ci95": [float(low), float(high)], "full_coverage": covered}
    return result


def summarize(rows, settings):
    rng = np.random.default_rng(settings["report_seed"])
    n = len(rows)
    bootstrap = rng.integers(n, size=(settings["paired_bootstraps"], n))
    curves = {m: [r["curves"][m] for r in rows] for m in METHODS}
    report = {"sources": n, "primary_target_budget": settings["primary_budget"],
              "fixed_target_copy_budgets": {}, "sustained_threshold": {},
              "target_score_copies_shared_total": sum(r["target_score_copies_shared"] for r in rows),
              "model_score_copies_per_arm_total": sum(r["model_score_copies_per_arm"] for r in rows)}
    report["fixed_steps"] = comparison({m: [c[-1] for c in cs] for m, cs in curves.items()}, bootstrap)
    for budget in settings["target_budgets"]:
        selected = {m: [next(p for p in reversed(c) if p["train"]["P"]["copies"] <= budget)
                        for c in cs] for m, cs in curves.items()}
        coverage = {m: sum(c[-1]["train"]["P"]["copies"] >= budget for c in cs) for m, cs in curves.items()}
        report["fixed_target_copy_budgets"][str(budget)] = comparison(selected, bootstrap, budget, coverage)
    for method, source_curves in curves.items():
        hits = []
        for curve in source_curves:
            for first, second in zip(curve, curve[1:]):
                if max(first["rmse"], second["rmse"]) <= settings["rmse_threshold"]:
                    hits.append(second)
                    break
        report["sustained_threshold"][method] = {"hits": len(hits), "censored": n-len(hits),
                                                "mean_training_cost_among_hits": mean_cost(hits)}
    return report


def pilot(protocol):
    # Separate seeds, actual full-sized subprocesses including interpreter imports.
    seeds = (91031, 91032, 91033)
    rows, times = [], []
    start = time.perf_counter()
    interactive = sys.stderr.isatty()
    print(f"timing 0/{len(seeds)}  0s", file=sys.stderr, end="\r" if interactive else "\n", flush=True)
    try:
        for seed in seeds:
            before = time.perf_counter()
            result = runner.evaluate(ROOT/protocol["entry"], protocol, {"id": f"timing-{seed}", "seed": seed})
            if result["metrics"]["accounting_error"]:
                raise ValueError("Pilot accounting failed")
            rows.append(result)
            times.append(time.perf_counter()-before)
            if interactive:
                line = f"timing {len(rows)}/{len(seeds)}  {sum(times):.1f}s  ETA {np.mean(times)*(len(seeds)-len(rows)):.1f}s"
                print("\r"+line.ljust(80), file=sys.stderr, end="", flush=True)
    finally:
        stage = "complete" if len(rows) == len(seeds) else "stopped"
        print(f"\r{stage} {len(rows)}/{len(seeds)}  {time.perf_counter()-start:.1f}s".ljust(82), file=sys.stderr)
    totals = len(protocol["cells"])
    report = summarize(rows, protocol["settings"])
    projected = {m: {k: round(v*totals) for k, v in mean_cost([r["curves"][m][-1] for r in rows]).items()}
                 for m in METHODS}
    result = {"pilot_seeds": seeds, "seconds_per_paired_source": times, "formal_sources": totals,
              "estimated_seconds": float(np.mean(times)*totals),
              "observed_rate_range_seconds": [min(times)*totals, max(times)*totals],
              "projected_training_counts": projected,
              "formal_target_score_copies": totals*rows[0]["target_score_copies_shared"],
              "formal_model_score_copies_all_arms": totals*len(METHODS)*rows[0]["model_score_copies_per_arm"],
              "formal_receipts_estimated_bytes": round(np.mean([len(runner.canonical(r)) for r in rows])*totals),
              "numpy": np.__version__, "python": sys.version.split()[0],
              "files_sha256": {str(p.relative_to(ROOT)): runner.digest(p.read_bytes()) for p in (
                  ROOT/f"research/protocols/{CARD}.json", ROOT/f"research/cards/{CARD}.md",
                  ROOT/protocol["entry"], Path(runner.__file__), *(ROOT/x for x in protocol["inputs"]))}}
    # Exercise the same aggregation on the pilot as will run after the formal experiment.
    if report["sources"] != len(seeds):
        raise ValueError("Pilot report incomplete")
    folder = ROOT/"runs"/CARD/"timing"
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder/f"pilot-{time.time_ns()}.json"
    runner.publish(dest, result)
    print(f"Pilot {times}. Estimated full wall time {result['estimated_seconds']:.1f}s.\n{dest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pilot", "run", "verify"))
    action = parser.parse_args().action
    protocol = runner.read(ROOT/f"research/protocols/{CARD}.json")
    if action == "pilot":
        pilot(protocol)
        return 0
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        status = runner.run(argparse.Namespace(card=CARD, verify=action == "verify", replay=False, confirm=False))
    folder = ROOT/stdout.getvalue().split()[0]
    if status:
        raise ValueError(f"Resource accounting failed. See {folder}")
    rows = [runner.read(folder/("cell-"+c["id"]+".json"))["body"]["observation"] for c in protocol["cells"]]
    report = summarize(rows, protocol["settings"])
    path = folder/"comparison.json"
    if action == "verify":
        if runner.read(path) != report:
            raise ValueError("Comparison differs from verified receipts")
    else:
        runner.publish(path, report)
    primary = report["fixed_target_copy_budgets"][str(report["primary_target_budget"])]
    print(f"{report['sources']} paired sources, target budget {report['primary_target_budget']}")
    for method, row in primary["methods"].items():
        print(f"{method:7s} RMSE {row['mean_rmse']:.5f}  coverage {row['sources_reaching_budget']}/{len(rows)}")
    for key, row in primary["paired_rmse_differences"].items():
        print(f"{key}: {row['mean']:+.5f}  paired CI {row['ci95']}")
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
