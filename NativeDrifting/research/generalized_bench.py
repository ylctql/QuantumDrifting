"""Timing only. Interleaved, equal-workload CPU tests for NATIVE-030."""
import json
from pathlib import Path
import platform
import sys
import time

import psutil
from curve_progress import Progress
from run import ROOT, digest, canonical, read, publish
from generalized_qdm import evaluate, threadpool_limits
from threadpoolctl import threadpool_info


def diff(one, two):
    if type(one) != type(two):
        raise ValueError("Type mismatch")
    if isinstance(one, dict):
        if one.keys() != two.keys():
            raise ValueError("Key mismatch")
        return max(diff(one[k], two[k]) for k in one)
    if isinstance(one, list):
        return max(diff(x, y) for x, y in zip(one, two, strict=True))
    if isinstance(one, float):
        return abs(one-two)
    if one != two:
        raise ValueError("Changed labels, counts or bills")
    return 0.


def main():
    spec = read(ROOT/"research/protocols/NATIVE-030.json")
    cfg = dict(spec["settings"])
    cfg.update(seed=cfg["timing_seed"], teachers=1, control_slots=8192)
    process = psutil.Process()
    target = ROOT/"runs/NATIVE-030/timing"
    target.mkdir(exist_ok=True, parents=True)
    report = dict(seed=cfg["seed"], entry=digest((ROOT/spec["entry"]).read_bytes()),
                  python=sys.version, platform=platform.platform(), physical=psutil.cpu_count(False),
                  logical=psutil.cpu_count(), available=psutil.virtual_memory().available,
                  start_load=psutil.cpu_percent(.25), results=[])
    base = {}
    with Progress("benchmark", 36) as bar:
        for rep, order in enumerate(((1, 2, 4), (1, 2, 4), (4, 1, 2), (2, 4, 1))):
            for nt in order:
                with threadpool_limits(nt, user_api="blas"):
                    libs = [r for r in threadpool_info() if r["user_api"] == "blas"]
                    if not libs or any(r["num_threads"] != nt for r in libs):
                        raise ValueError(libs)
                    for n in (0, 4, 6):
                        t = time.perf_counter()
                        out = evaluate(cfg, n)
                        result = target/f"bench-{rep}-{nt}-{n}.json"
                        if result.exists():
                            raise RuntimeError("Use a fresh timing directory")
                        publish(result, out)
                        verify = read(result)
                        if canonical(out) != canonical(verify):
                            raise ValueError("Write/read mismatch")
                        elapsed = time.perf_counter()-t
                        dev = diff(base.setdefault(n, verify), verify)
                        if not out["metrics"]["tech_ok"] or dev > 1e-10:
                            raise ValueError((dev, out["metrics"]))
                        report["results"].append(dict(round=rep, n=n, threads=nt, seconds=elapsed,
                            rss_peak=process.memory_info().peak_wset, deviation=dev,
                            file=result.name, sha256=digest(result.read_bytes()),
                            reads=out["metrics"]["reads"]))
                        bar.advance()
    report["blas"] = [r["internal_api"]+":"+r["version"] for r in libs]
    publish(target/"times.json", report)


if __name__ == "__main__":
    main()
