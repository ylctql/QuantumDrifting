"""Run and resume the development and variance phases of NATIVE-014."""
import argparse
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
from itertools import product
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tempfile
import time

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import run as io
sys.path.insert(0, str(io.ROOT/"experiments"))
from shared_circuits import CELLS
from shared_scoring import score_point, teacher_for
from shared_training import train
from shared_planning import size_plan

SPEC = "research/protocols/NATIVE-014.json"
FILES = [SPEC, "research/cards/NATIVE-014.md", "research/run.py", "research/shared_comparison.py",
         "research/shared_planning.py", "research/shared_checks.py", "experiments/distill_circuits.py",
         "experiments/shared_circuits.py", "experiments/shared_training.py", "experiments/shared_scoring.py"]


@dataclass(frozen=True)
class Job:
    stage: str
    base: int
    cell: int
    instance: int
    replica: int
    k: int
    arch: str
    rule: str
    candidate: int
    config: tuple
    budgets: tuple
    panel: int
    saved: str = ""

    @property
    def key(self):
        return f"c{self.cell}-t{self.instance:03}-r{self.replica}-k{self.k}-{self.arch}-{self.rule}-{self.candidate}"


def read_receipt(path, sig, job):
    data = io.read(path)
    body = data["body"]
    if (data["sha256"] != io.digest(io.canonical(body)) or body["signature"] != sig
            or body["key"] != job.key or body["stage"] != job.stage or body["panel"] != job.panel):
        raise ValueError(f"Receipt mismatch: {path}")
    audit(job, body)
    return body


def audit(job, body):
    curve = body["curve"]
    if [p["budget"] for p in curve] != list(job.budgets):
        raise ValueError("Incomplete budget path")
    last = body["executed"]
    for item, budget in [(p["paid"], p["budget"]) for p in curve]+[(last, job.budgets[-1])]:
        p, q, inv = item["teacher"], item["student"], item["inverse"]
        if min(p, q) < 0 or p > budget or inv != p+q or inv > 4*budget or item["max_replay"] > 128:
            raise ValueError("Unbalanced finite-copy bill")
    if last["teacher"] != job.budgets[-1] and last["inverse"] != 4*job.budgets[-1]:
        raise ValueError("Training stopped before budget cutoff")
    for point in curve:
        weights = np.array(point["weights"])
        if (weights.shape != (job.k, 2*(3*CELLS[job.cell][1]-1)) or not np.all(np.isfinite(weights))
                or len(point["scores"]) != 2 or not np.all(np.isfinite([v["energy"] for v in point["scores"]]))):
            raise ValueError("Invalid model or missing panel scores")


def worker(args):
    job, sig, folder = args
    teacher = teacher_for(job.base, job.cell, job.instance)
    if job.saved:
        # Inputs were signature-checked by the development collector.
        source = io.read(Path(job.saved))
        if source["sha256"] != io.digest(io.canonical(source["body"])) or source["body"]["signature"] != sig:
            raise ValueError("Rescore source changed")
        curve, bill = source["body"]["curve"], source["body"]["executed"]
        train_seconds = 0.
    else:
        curve, bill, train_seconds = train(teacher, job.arch, job.rule, job.k, job.config,
                                           (job.base, job.cell, job.instance, job.replica), job.budgets)
    tick = time.perf_counter()
    for point in curve:
        point["scores"] = score_point(job.base, job.cell, job.instance, job.replica, job.arch,
                                      point["weights"], point["budget"], job.panel)
    score_seconds = time.perf_counter()-tick
    n = teacher.n
    # Exact random-field evolution is a forward black box without a registered
    # gate synthesis. Keep its invocation cost explicit on the CX axis.
    per_teacher_cx = {"bank":16*(n-1), "control":16*(n-1), "pauli":0,
                      "phase":0, "mixed":2, "exchange":None}[teacher.family]
    student_cx = 4*(n-1)
    for item in [p["paid"] for p in curve] + [bill]:
        item["student_cx"] = student_cx * (item["student"]+item["inverse"])
        item["bell_cx"] = 2*n*item["inverse"]
        item["teacher_cx"] = None if per_teacher_cx is None else per_teacher_cx*item["teacher"]
    body = dict(key=job.key, stage=job.stage, signature=sig, panel=job.panel, config=job.config,
                curve=curve, executed=bill)
    audit(job, body)
    path = folder/job.stage/(job.key+".json")
    payload = dict(body=body, sha256=io.digest(io.canonical(body)))
    tick = time.perf_counter()
    io.publish(path, payload)
    io_seconds = time.perf_counter()-tick
    if job.stage.startswith("timing"):
        try:
            import psutil
            mem = psutil.Process().memory_info()
            peak_bytes = getattr(mem, "peak_wset", mem.rss)
        except ImportError:
            peak_bytes = None
    else:
        peak_bytes = None
    return job.key, extract(body), (train_seconds, score_seconds, io_seconds, path.stat().st_size, peak_bytes)


def extract(body):
    return np.array([p["energy"] for p in body["curve"][-1]["scores"]])


def collect(jobs, folder, sig, workers, verify=False):
    stage = jobs[0].stage
    directory = folder/stage
    if not verify:
        directory.mkdir(exist_ok=True)
    start = last = time.monotonic()
    tty = sys.stderr.isatty()
    rows, perf, todo = {}, {}, []
    resumed = 0
    def show(status, force=False, final=False):
        nonlocal last
        now = time.monotonic()
        if not force and now-last < (.7 if tty else 30):
            return
        elapsed = now-start
        completed = len(rows)-resumed
        eta = f"  ETA {(now-work_start)*(len(jobs)-len(rows))/completed/60:.1f} min" if completed > 0 else ""
        line = f"{stage} {status}  {len(rows)}/{len(jobs)}  elapsed {elapsed/60:.1f} min{eta}"
        print(("\r"+line.ljust(110)) if tty else line, file=sys.stderr,
              end="\n" if final or not tty else "", flush=True)
        last = now
    work_start = start
    pool = None
    try:
        show("checking", True)
        for job in jobs:
            path = directory/(job.key+".json")
            if verify or path.exists():
                rows[job.key] = extract(read_receipt(path, sig, job))
                resumed += 1
                show("checking")
            else:
                todo.append((job, sig, folder))
        work_start = time.monotonic()
        if todo:
            show("running", True)
            pool = mp.get_context("spawn").Pool(min(workers, len(todo)))
            stream = pool.imap_unordered(worker, todo, chunksize=1)
            while len(rows) < len(jobs):
                try:
                    key, row, times = stream.next(timeout=.7)
                    rows[key], perf[key] = row, times
                except mp.TimeoutError:
                    pass
                show("running")
            pool.close()
            pool.join()
            pool = None
        show("verified" if verify else "complete", True, True)
    except BaseException:
        if pool is not None:
            pool.terminate()
            pool.join()
        show("interrupted/failed", True, True)
        raise
    return rows, perf, time.monotonic()-start


def arm_key(k, arch, rule):
    return f"k{k}-{arch}-{rule}"


def build_jobs(spec, stage, count, replicas, lock=None):
    configs = list(product(spec["rates"], spec["local_readouts"], spec["batches"]))
    jobs = []
    for i, cell, replica in product(range(count), range(len(CELLS)), range(replicas)):
        for k, arch, rule in product(spec["capacities"], spec["architectures"], spec["rules"]):
            arm = arm_key(k, arch, rule)
            options = range(len(configs)) if lock is None else [lock[str(cell)]["choices"][arm]]
            panel = spec["panel_sizes"][0] if lock is None else lock[str(cell)]["panel"]
            for candidate in options:
                jobs.append(Job(stage, spec["seeds"][stage], cell, i, replica, k, arch, rule,
                                candidate, configs[candidate], tuple(spec["budgets"]), panel))
    return jobs


def select(spec, jobs, rows):
    lock = {}
    for cell in sorted({j.cell for j in jobs}):
        subset = [j for j in jobs if j.cell == cell]
        grouped = {}
        for j in subset:
            grouped.setdefault((arm_key(j.k, j.arch, j.rule), j.candidate), []).append(rows[j.key])
        choices, errors = {}, []
        for k, rule in product(spec["capacities"], spec["rules"]):
            arms = [arm_key(k, a, rule) for a in ("branch", "shared")]
            for arm in arms:
                choices[arm] = min((c for key, c in grouped if key == arm),
                                   key=lambda c: (np.mean(grouped[arm, c]), c))
            # Pair two panels, retaining the shared teacher and initialisation.
            a, b = (np.array(grouped[arm, choices[arm]]) for arm in arms)
            errors.append(float(np.sqrt(np.mean(np.diff(b-a, axis=1)**2))/2))
        lock[str(cell)] = dict(choices=choices, panel=subset[0].panel, worst_panel_se=max(errors))
    return lock


def drive(spec, folder, sig, workers, verify=False):
    jobs = build_jobs(spec, "development", spec["development_teachers"], 1)
    rows, _, _ = collect(jobs, folder, sig, workers, verify)
    lock = select(spec, jobs, rows)
    for size in spec["panel_sizes"][1:]:
        repeat = [replace(j, stage=f"rescore-{size}", panel=size,
                          saved=str(folder/"development"/(j.key+".json")))
                  for j in jobs if lock[str(j.cell)]["worst_panel_se"] > spec["panel_se_target"]
                  and lock[str(j.cell)]["panel"] < size]
        if not repeat:
            break
        scores, _, _ = collect(repeat, folder, sig, workers, verify)
        lock.update(select(spec, repeat, scores))
    def publish(name, value):
        if verify:
            if io.read(folder/name) != value:
                raise ValueError(f"Cannot reproduce {name}")
        else:
            io.publish(folder/name, value)
    publish("configuration-lock.json", lock)
    variances = build_jobs(spec, "variance", spec["variance_teachers"], spec["variance_replicas"], lock)
    rows, _, _ = collect(variances, folder, io.digest(io.canonical([sig, lock])), workers, verify)
    plan = size_plan(variances, rows)
    publish("variance-plan.json", plan)
    print(folder/"variance-plan.json", flush=True)


def manifest():
    return dict(files={f:io.digest((io.ROOT/f).read_bytes()) for f in FILES},
                python=sys.version.split()[0], numpy=version("numpy"), scipy=version("scipy"))


def timing(spec, workers, sig):
    jobs = []
    # Two disjoint teachers per cell. Cross both rules, architectures and measurement
    # modes. Rotate batch size and K across the two teachers.
    for cell, i, (a, r, local) in product(range(len(CELLS)), range(2),
                                          product(range(2), range(2), range(2))):
        slot = (a+r+local+i)%2
        cap = (2048, 8192)[i]
        jobs.append(Job("timing", spec["seeds"]["timing"], cell, i, 0, (4, 8)[slot],
                        ("branch", "shared")[a], ("qdm", "ot")[r], local,
                        (.03, bool(local), (4, 8)[slot]), (cap,), 256))
    with tempfile.TemporaryDirectory(dir=io.ROOT/"runs") as tmp:
        folder = Path(tmp)
        _, times, elapsed = collect(jobs, folder, sig, workers)
        full = []
        for cell, arch, rule, local, batch in [(0,"branch","qdm",False,4),(3,"shared","ot",True,8),
                (4,"shared","qdm",False,8),(6,"shared","qdm",True,4),(7,"branch","ot",False,4),
                (9,"shared","qdm",True,8)]:
            full.append(Job("timing-full", spec["seeds"]["timing"], cell, 2, 0, 8, arch, rule, 0,
                            (.03,local,batch),tuple(spec["budgets"]),256))
        _, full_times, full_wall = collect(full, folder, sig, workers)
        extra = {}
        for size in (512, 1024):
            samples = [replace(j, stage=f"timing-score{size}", panel=size,
                               saved=str(folder/"timing"/(j.key+".json")))
                       for j in jobs if j.instance == 1 and j.rule == "ot" and j.candidate == 0]
            _, measured, wall = collect(samples, folder, sig, workers)
            extra[str(size)] = dict(wall_seconds=wall,
                samples=[dict(job=asdict(replace(j,saved="")),score=measured[j.key][1],
                              io=measured[j.key][2],bytes=measured[j.key][3],
                              worker_peak_bytes=measured[j.key][4]) for j in samples])
    sample = [dict(job=asdict(j), train=times[j.key][0], score=times[j.key][1],
                   io=times[j.key][2], bytes=times[j.key][3], worker_peak_bytes=times[j.key][4]) for j in jobs]
    return dict(signature=sig, workers=workers, wall_seconds=elapsed, samples=sample, scoring=extra,
                full_wall_seconds=full_wall, full=[dict(job=asdict(j), train=full_times[j.key][0],
                    score=full_times[j.key][1], io=full_times[j.key][2], bytes=full_times[j.key][3],
                    worker_peak_bytes=full_times[j.key][4]) for j in full])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("run", "verify", "time", "smoke"))
    p.add_argument("--workers", type=int, default=None)
    args = p.parse_args()
    spec = io.read(io.ROOT/SPEC)
    workers = spec["workers"] if args.workers is None else args.workers
    if workers < 1:
        p.error("workers must be positive")
    meta = manifest()
    sig = io.digest(io.canonical(meta))
    folder = io.ROOT/"runs"/"NATIVE-014"/sig[:16]
    if args.action == "time":
        from shared_planning import estimate
        result = timing(spec, workers, sig)
        result["projection"] = estimate(result, spec)
        path = io.ROOT/"research/notes/NATIVE-014-timing.json"
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".json", delete=False) as f:
            f.write(io.canonical(result))
        os.replace(f.name, path)
        print(result["projection"], flush=True)
    elif args.action == "smoke":
        from shared_checks import check
        check()
        with tempfile.TemporaryDirectory(dir=io.ROOT/"runs") as tmp:
            # Exercise tuning, selection, independent variance, persistence and read-only replay.
            s = dict(spec, development_teachers=1, variance_teachers=2, budgets=[256, 1024],
                     rates=[.03], batches=[4], local_readouts=[True], panel_sizes=[12,16], panel_se_target=0.,
                     seeds={"development":spec["seeds"]["smoke"], "variance":spec["seeds"]["smoke"]+1})
            drive(s, Path(tmp), "smoke", workers)
            # Remove only one receipt inside this temporary smoke suite. Recovery
            # must regenerate it identically without refitting completed peers.
            missing = next((Path(tmp)/"development").glob("*.json"))
            expected = io.read(missing)
            missing.unlink()
            drive(s, Path(tmp), "smoke", workers)
            if io.read(missing) != expected:
                raise ValueError("Resumed trajectory diverged")
            drive(s, Path(tmp), "smoke", workers, verify=True)
    else:
        folder.mkdir(parents=True, exist_ok=True)
        if args.action == "verify":
            if io.read(folder/"manifest.json") != meta:
                raise ValueError("Manifest mismatch")
        else:
            io.publish(folder/"manifest.json", meta)
        drive(spec, folder, sig, workers, verify=args.action == "verify")


if __name__ == "__main__":
    main()
