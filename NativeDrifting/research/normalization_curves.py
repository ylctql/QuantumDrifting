"""NATIVE-031: from any cwd use check, bench, run, verify or replay."""
import argparse
import csv
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, wait, FIRST_COMPLETED
from importlib.metadata import version
from itertools import product
import json
import os
import platform
import signal
import sys
import time

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS",
            "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np
import run as io
from curve_progress import Progress
sys.path.insert(0, str(io.ROOT/"experiments"))
import local_drift as drift
import normalization_analysis as analysis

SPEC = io.read(io.ROOT/"research/protocols/NATIVE-031.json")
ROOT = io.ROOT/"runs"/SPEC["card"]


def manifest():
    return dict(card=SPEC["card"], split=SPEC["split"], python=platform.python_version(),
                packages={k: version(k) for k in SPEC["packages"]},
                files={k: io.digest(io.project_file(k).read_bytes()) for k in SPEC["files"]})


def stable(obj):
    return io.digest(io.canonical(obj))


def folder_for(man):
    return ROOT/stable(man)[:16]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_bill(n, b, alpha, steps=None):
    for side in ("P", "Q"):
        z = b[side]
        require(set(z) == set(drift.FIELDS) and all(type(v) is int and v >= 0 for v in z.values()),
                "Invalid counter")
        require(z["peak"] <= 128 and z["over_cap"] <= z["rejected"] and
                z["screen"] <= 120*z["handles"] and z["retry"] <= z["rejected"] and
                0 <= z["handles"]-z["accepted"]-z["rejected"] <= 1 and
                0 <= z["shifts"]-8*z["accepted"] <= 7, "Replay or shift accounting")
        if steps is not None:
            require(z["accepted"]+z["zero"] == 32*steps and
                    z["handles"] == 32*steps+z["retry"] and z["shifts"] == 8*z["accepted"]
                    and z["rejected"] == z["zero"]+z["retry"], "Incomplete update")
        require((alpha != 0 or z["retry"] == 0) and
                (alpha != 1 or z["zero"] == 0), "Endpoint rule")
    counts = [[b[s][k] for k in drift.FIELDS] for s in ("P","Q")]
    require(drift.charge(counts,n)==b, "Resource mismatch")


def audit(cfg, key, state):
    n, _, _, _, a = key
    check_bill(n, state["executed"], a)
    require(state["executed"]["inverse"] == cfg["total"][-1], "Wrong total")
    require(set(state["points"]) == {"steps","total","teacher"}, "Missing curves")
    for kind, path in state["points"].items():
        missed = state["missing"].get(kind, [])
        require((kind != "total" or not missed) and
                [p["cap"] for p in path]+missed == cfg[kind], "Missing observations")
        last = -1
        for pt in path:
            step, cap, b, tail = (pt[k] for k in ("updates","cap","paid","tail"))
            check_bill(n,b,a,step)
            require(step >= last and 0 <= tail and 0 <= pt["teacher_charged"]-b["teacher"] <= tail
                    and b["inverse"]+tail <= cfg["total"][-1], "Invalid budget cut")
            last = step
            actual = dict(total=b["inverse"]+tail, teacher=pt["teacher_charged"], steps=step)
            require(actual[kind]==cap and
                    np.shape(pt["weights"]) == (4,6*n-2) and len(pt["panels"]) == 2,
                    "Checkpoint mismatch")
            for v in pt["panels"]:
                A,B,C,D,R = [v[k] for k in "ABCDR"]
                require(0 <= min(A,B,C) <= max(A,B,C) <= 1 and D == A+B-2*C and
                        A+B>0 and R==D/(A+B), "Score mismatch")
    end = state["points"]["total"][-1]
    require(end["teacher_charged"] == state["executed"]["teacher"], "Tail mismatch")
    for side in ("P","Q"):
        require(all(end["paid"][side][k] <= state["executed"][side][k] for k in drift.FIELDS),
                "Nonmonotone final resource count")


def keys(cfg):
    # Distribute expensive arms early without changing their random streams.
    return list(product(reversed(cfg["widths"]), range(cfg["teachers"]), range(cfg["replicas"]),
                        cfg["modes"], cfg["alphas"]))


def file_for(folder, key):
    n, t, r, mode, a = key
    return folder/f"n{n}-t{t:03}-r{r}-{mode}-a{int(2*a)}.json"


def load(folder, sig, cfg, key):
    path = file_for(folder, key)
    item = io.read(path)
    body = item["body"]
    require(stable(body) == item["sha256"] and body["signature"] == sig and
            body["key"] == list(key), f"Invalid receipt {path}")
    audit(cfg, key, body["state"])
    return body["state"]


def work(folder, sig, cfg, key, replay):
    start = time.perf_counter()
    state = drift.train(cfg, key)
    t = time.perf_counter()
    drift.evaluate(cfg, key, state)
    u = time.perf_counter()
    target = file_for(folder, key)
    if not replay:
        body = dict(key=list(key), signature=sig, state=state)
        io.publish(target, dict(sha256=stable(body),body=body))
    stored = load(folder, sig, cfg, key)
    require(stored == state, f"Determinism error {key}")
    end = time.perf_counter()
    return dict(key=key, train=t-start, score=u-t, receipt=end-u, digest=stable(state),
                size=target.stat().st_size, reads=state["executed"]["inverse"])


@contextmanager
def exclusive(folder):
    with (folder/"run.lock").open("a+b") as f:
        f.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Another job owns this run directory") from exc
        yield


def worker_start():
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def executor(kind, count):
    if kind == "threads":
        return ThreadPoolExecutor(count)
    if kind == "processes":
        return ProcessPoolExecutor(count, initializer=worker_start)
    raise ValueError(kind)


def warm():
    # Distinct development seed, even when launching a production job.
    cfg = dict(SPEC, seed=SPEC["check_seed"], total=[0,2048], steps=[], teacher=[], panel=8)
    k = (4,0,0,"local",.5)
    drift.evaluate(cfg,k,drift.train(cfg,k))
    return os.getpid()


def run_tasks(folder, sig, cfg, pool, todo, label, replay=False, cost=None):
    cached = len(keys(cfg))-len(todo)
    def weight(k):
        return 1 if cost is None else cost[f"{k[0]}-{k[3]}-{k[4]}"]
    stats = []
    with Progress(label, len(todo)+cached, cached, sum(map(weight,todo))) as prog:
        jobs = {pool.submit(work,folder,sig,cfg,k,replay): k for k in todo}
        try:
            while jobs:
                done,_ = wait(jobs,timeout=.4,return_when=FIRST_COMPLETED)
                for job in done:
                    stats.append(job.result())
                    prog.advance(weight=weight(jobs.pop(job)))
                prog.show()
        except BaseException:
            for job in jobs:
                job.cancel()
            raise
    return stats


def available(folder, sig, cfg):
    todo = []
    for k in keys(cfg):
        if file_for(folder,k).is_file():
            load(folder,sig,cfg,k)
        else:
            todo.append(k)
    return todo


def finish(folder, sig, cfg, verify=False):
    rows = []
    with Progress("Verify paths and curves",len(keys(cfg))+3) as prog:
        for k in keys(cfg):
            rows.append((k,load(folder,sig,cfg,k)))
            prog.advance()
        report, tables = analysis.summarize(cfg,rows)
        report["signature"] = sig
        prog.advance()
        for fn, payload in tables.items():
            if verify or (folder/fn).exists():
                require((folder/fn).read_bytes()==payload, f"Table mismatch {fn}")
            else:
                analysis.write_file(folder/fn,payload)
        if not verify:
            analysis.write_file(folder/"curves.png",analysis.plot(report))
        report["plot_sha256"] = io.digest((folder/"curves.png").read_bytes())
        prog.advance()
        if not verify:
            io.publish(folder/"summary.json",report)
        require(io.read(folder/"summary.json")==report, "Summary mismatch")
        prog.advance()
    return report


def execute(action):
    man = manifest()
    sig, folder = stable(man), folder_for(man)
    if action == "bench" or action == "check":
        import normalization_checks as checks
        return checks.prepare(sys.modules[__name__], action, sig)
    if action == "status":
        remain = available(folder,sig,SPEC)
        print(folder, len(keys(SPEC))-len(remain), "/", len(keys(SPEC)), "complete")
        return
    if action == "run":
        folder.mkdir(parents=True,exist_ok=True)
    with exclusive(folder):
        if action == "run":
            io.publish(folder/"manifest.json",man)
        require(io.read(folder/"manifest.json")==man, "Manifest mismatch")
        with Progress("Check prior receipts",1) as bar:
            todo = available(folder,sig,SPEC)
            bar.advance()
        if action != "run":
            require(not todo,"Incomplete run")
        if action=="replay":
            todo = keys(SPEC)
        if todo:
            choice = io.read(ROOT/"timing"/sig[:16]/"selection.json")
            require(choice["signature"] == sig,"Wrong benchmark")
            print("NATIVE-031", sig[:16], choice["kind"], choice["count"], flush=True)
            with Progress("Kernel setup",1) as bar:
                warm()
                bar.advance()
            with executor(choice["kind"], choice["count"]) as pool:
                run_tasks(folder,sig,SPEC,pool,todo,"Replay" if action=="replay" else "Fit + score",
                          action=="replay", choice["weight"])
        done = (folder/"summary.json").is_file()
        if not done and action=="run":
            finish(folder,sig,SPEC)
        summary = finish(folder,sig,SPEC,True)
        print(summary["decision"], folder, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("run","status","check","bench","verify","replay"))
    try:
        execute(p.parse_args().action)
    except KeyboardInterrupt:
        sys.exit("Interrupted. Completed receipts are reusable.")
    except Exception as exc:
        print("FAILED:", exc, file=sys.stderr)
        raise
