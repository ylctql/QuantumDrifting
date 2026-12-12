"""NATIVE-020 | paired, resumable learning curves at common total readout caps."""
import argparse
from contextlib import ExitStack
from importlib.metadata import version
import os
import sys
import time

import curve_jobs as cj
import numpy as np
from curve_jobs import io, old
from curve_progress import Progress, clock
from curve_report import export, status
from curve_score import Panels, aggregate, backend, plateau, verdict

ROOT = io.ROOT/"runs/NATIVE-020"
FILES = [cj.SPEC, "research/cards/NATIVE-020.md", "research/curve_progress.py", "research/curve_jobs.py",
         "research/curve_score.py", "research/curve_report.py", "research/budget_curves.py",
         "experiments/budget_path.py"]


def manifest(spec, mode):
    info = old.manifest()
    info["files"].update({f:io.digest(io.project_file(f).read_bytes()) for f in FILES+[spec["configuration"]]})
    info.update(backend=mode, split=spec["split"], matplotlib=version("matplotlib"))
    if mode == "cuda":
        info.update(torch=version("torch"))
    return info


def signature(obj):
    return io.digest(io.canonical(obj))


def audit(j, cap, state, prev):
    expected = (j.k, 2*(3*old.CELLS[j.cell][1]-1))
    for field in ("weights", "first", "second"):
        a = np.asarray(state[field])
        if a.shape != expected or not np.isfinite(a).all():
            raise ValueError(f"Invalid {field} in {j.key}")
    if (len(state["rng"]) != 6 or sorted(state["order"]) != list(range(expected[1]))
            or len(state["scores"]) != 2 or not np.isfinite(state["scores"]).all()
            or state["updates"] < (prev["updates"] if prev else 0)):
        raise ValueError(f"Invalid path {j.key}")
    before, last = state["paid"], state["executed"]
    if last["inverse"] != cap or before["inverse"] > cap:
        raise ValueError(f"Total cap mismatch {j.key}")
    for b in (before, last):
        if (min(b["teacher"], b["student"], b["rejected"], *b["handles"]) < 0
                or b["inverse"] != b["teacher"]+b["student"] or b["max_replay"] > 128
                or (j.rule == "ot" and b["student"])):
            raise ValueError(f"Invalid bill {j.key}")
    for key in ("teacher", "student", "rejected", "max_replay"):
        if before[key] > last[key] or (prev and prev["paid"][key] > before[key]):
            raise ValueError(f"Nonmonotone bill {j.key}")


def read_stage(directory, sig, jobs, cap, previous):
    rows = {}
    for path in directory.glob("*.json"):
        data = io.read(path)
        key = path.stem
        row = data["row"]
        if key not in jobs or data["sha256"] != signature([sig, key, cap, row]):
            raise ValueError(f"Receipt mismatch {path}")
        audit(jobs[key], cap, row, previous.get(key))
        rows[key] = row
    return rows


def denominators(folder, jobs, workers):
    path = folder/"spread.json"
    keys = list(dict.fromkeys((j.base, j.cell, j.instance) for j in jobs))
    if path.exists():
        data = io.read(path)
    else:
        if workers is None:
            raise ValueError("Missing normalization file")
        found = {}
        with Progress("Normalize", len(keys)) as bar:
            for key, value in cj.consume(workers.imap_unordered(cj.normalize, keys), bar):
                found[key] = value
                bar.advance()
        vals = [found[k] for k in keys]
        data = dict(values=vals, sha256=signature([keys, vals]))
        io.publish(path, data)
    vals = data["values"]
    if data["sha256"] != signature([keys, vals]) or min(vals) <= 0:
        raise ValueError("Invalid normalization file")
    return dict(zip(keys, vals, strict=True))


def reason_for(history, spec):
    if history[-1]["cap"] == spec["budgets"][-1]:
        return "limit"
    return "plateau" if history[-1]["plateau"]["stop"] else "running"


def complete(spec, jobs, cap, rows, history):
    point = aggregate(spec, jobs, rows, cap)
    history.append(point)
    point["plateau"] = plateau(history, spec["stop"])
    return reason_for(history, spec)


def verify(folder, spec, jobs, sig):
    if signature(io.read(folder/"manifest.json")) != sig:
        raise ValueError("Unexpected manifest")
    denominators(folder, jobs, None)
    saved = io.read(folder/"summary.json")
    if saved["signature"] != sig or not saved["points"]:
        raise ValueError("Unexpected summary")
    history, previous = [], {}
    index = {j.key:j for j in jobs}
    with Progress("Verify", len(jobs)*len(saved["points"])) as bar:
        for i, cap in enumerate(spec["budgets"]):
            rows = read_stage(folder/str(cap), sig, index, cap, previous)
            reason = complete(spec, jobs, cap, rows, history)
            if history[-1] != saved["points"][i]:
                raise ValueError(f"Summary mismatch at {cap}")
            bar.advance(len(rows))
            previous = rows
            if reason != "running" or len(history) == len(saved["points"]):
                break
    prediction = verdict(history) if reason != "running" else None
    if history != saved["points"] or reason != saved["status"] or prediction != saved["prediction_met"]:
        raise ValueError("Stop decision or curve mismatch")


def run(folder, info, spec, jobs, count, *, interrupt_at=None):
    sig = signature(info)
    folder.mkdir(parents=True, exist_ok=True)
    io.publish(folder/"manifest.json", info)
    history, previous = [], {}
    index = {j.key:j for j in jobs}
    scorer = Panels(info["backend"], spec["panel_id"])
    workers = None
    started = time.monotonic()
    print(f"{len(jobs)} paths | {count} CPU workers + {info['backend'].upper()} scoring | {folder}", flush=True)
    try:
        status(folder, "running", history)
        saved = folder/"summary.json"
        last_export = len(io.read(saved)["points"]) if saved.exists() else 0
        with ExitStack() as stack:
            for number, cap in enumerate(spec["budgets"], 1):
                directory = folder/str(cap)
                directory.mkdir(exist_ok=True)
                rows = read_stage(directory, sig, index, cap, previous)
                missing = [j for j in jobs if j.key not in rows]
                if missing and workers is None:
                    workers = stack.enter_context(cj.pool(count))
                    spreads = denominators(folder, jobs, workers)
                label = f"{number:02}/{len(spec['budgets'])} {cap:,}"
                status(folder, "running", history, cap=cap, cached=len(rows))
                with Progress(label, len(jobs), len(rows), sum(map(cj.weight, missing))) as bar:
                    if missing:
                        batch = [(j, cap, previous.get(j.key)) for j in missing]
                        for j, state, _ in cj.consume(workers.imap_unordered(cj.task, batch), bar):
                            spread = spreads[j.base, j.cell, j.instance]
                            state["scores"] = scorer.score(j, state["weights"], spread)
                            audit(j, cap, state, previous.get(j.key))
                            io.publish(directory/(j.key+".json"),
                                       dict(row=state, sha256=signature([sig, j.key, cap, state])))
                            rows[j.key] = state
                            bar.advance(weight=cj.weight(j))
                            if interrupt_at == (cap, len(rows)):
                                raise KeyboardInterrupt
                    reason = complete(spec, jobs, cap, rows, history)
                    p = history[-1]
                    s, stop = p["suite"], p["plateau"]
                    flat = f" flat={stop['streak']}/{spec['stop']['consecutive']}" if stop["eligible"] else ""
                    cached = " saved" if not missing else ""
                    bar.show(f"QDM={s['qdm']:.4f} OT={s['ot']:.4f} gap={s['gap']:+.4f}{flat}{cached}")
                if missing or reason != "running" or number > last_export:
                    export(folder, sig, spec, history, reason)
                previous = rows
                if reason != "running":
                    break
        verify(folder, spec, jobs, sig)
        status(folder, reason, history, verified=True)
        print(f"Done | {reason} | {len(history)} points | {clock(time.monotonic()-started)} | {folder/'curves.png'}", flush=True)
    except BaseException as exc:
        label = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        status(folder, label, history, detail=str(exc))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify", "bench", "check"))
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    if not 1 <= args.workers <= 32:
        parser.error("workers must be between 1 and 32")
    spec = io.read(io.ROOT/cj.SPEC)
    if args.action == "bench":
        cj.benchmark(spec, [6, 8, 10, 12, 16])
        return
    if args.action == "verify" and args.device == "auto":
        found = [p for p in ROOT.glob("*/summary.json") if p.is_file()]
        if len(found) != 1:
            parser.error("select an existing run with --device cpu or --device cuda")
        mode = io.read(found[0].parent/"manifest.json")["backend"]
    else:
        with Progress("Device", 1) as bar:
            mode = backend(args.device)
            bar.advance()
            bar.show(mode.upper())
    if args.action == "check":
        from curve_checks import checks
        checks(spec, mode, args.workers)
        return
    info = manifest(spec, mode)
    folder = ROOT/signature(info)[:16]
    jobs = cj.build(spec)
    if args.action == "verify":
        verify(folder, spec, jobs, signature(info))
    else:
        run(folder, info, spec, jobs, args.workers)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted | saved receipts retained | rerun the same command to resume", file=sys.stderr)
        sys.exit(130)
    except Exception as error:
        print(f"Failed | {type(error).__name__}: {error} | saved receipts retained", file=sys.stderr)
        sys.exit(1)
