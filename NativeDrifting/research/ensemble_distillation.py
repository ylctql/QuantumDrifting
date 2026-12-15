"""NATIVE-036 | check, bench, run (resumable), verify (read only)."""
import argparse
import csv
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import signal
import sys
import tempfile
from time import perf_counter

for var in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[var] = "1"

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "experiments"))
import numpy as np
from curve_progress import Progress, clock
from ensemble_path import Job, matrices, probabilities, require, train
from ensemble_metrics import aggregate, compare, outcome, score, select

ROOT = BASE / "runs/NATIVE-036"
PROTOCOL = BASE / "research/protocols/NATIVE-036.json"
CARD = BASE / "research/cards/NATIVE-036.md"


def read(path):
    return json.loads(path.read_bytes())


def encode(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()


def digest(data):
    return sha256(encode(data)).hexdigest()


def publish(path, obj, verify=False):
    """Only publish complete files. A different existing receipt is an error."""
    data = obj if isinstance(obj, bytes) else encode(obj)
    if verify or path.exists():
        require(path.read_bytes() == data, f"Content mismatch: {path}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as out:
        tmp = Path(out.name)
        out.write(data)
        out.flush()
        os.fsync(out.fileno())
    try:
        if os.name == "nt":
            tmp.rename(path)
        else:
            os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def inputs():
    cfg = read(PROTOCOL)
    paths = [CARD, PROTOCOL] + [BASE / f for f in cfg["dependencies"]]
    files = {p.relative_to(BASE).as_posix(): sha256(p.read_bytes()).hexdigest() for p in paths}
    require(sha256(PROTOCOL.read_bytes()).hexdigest() in CARD.read_text(encoding="utf-8"), "Protocol hash")
    require(cfg["split"] == "development" and len(set(cfg["seeds"].values())) == len(cfg["seeds"]), "Split")
    info = dict(card=cfg["card"], files=files, python=platform.python_version(),
                packages={pkg: version(pkg) for pkg in cfg["packages"]})
    return cfg, info


def jobs(cfg, stage, lock=None):
    # Interleave methods so early throughput includes both rejection sampling and OT.
    grid = range(len(cfg["rate_and_multiplier"])) if lock is None else (None,)
    return [Job(stage, cfg["seeds"][stage], t, r, m, c if lock is None else lock["choices"][m])
            for t in range(cfg[stage+"_teachers"]) for r in range(cfg[stage+"_starts"])
            for c in grid for m in cfg["methods"]]


def audit(job, row, cfg):
    require(row["job"] == asdict(job), "Wrong job")
    points = row["points"]
    end = points[-1]["bill"]
    require(end["teacher"] == cfg["teacher_cap"] or end["bell"] == cfg["total_cap"], "Incomplete path")
    expected = {(a, k) for a in ("teacher", "total") for k in cfg[a+"_grid"]
                if k <= end["teacher" if a == "teacher" else "bell"]}
    if end["teacher"] < cfg["teacher_cap"]:
        expected.add(("end", end["bell"]))
    require(len(points) == len(expected) and {(p["axis"], p["cap"]) for p in points} == expected, "Grid")
    last = [0, 0, 0]
    rule = cfg["score"]
    for p in points:
        b = p["bill"]
        t, s = b["teacher"], b["student"]
        require(p["cap"] == (t if p["axis"] == "teacher" else t+s), "Budget label")
        require(0 <= t <= cfg["teacher_cap"] and s >= 0 and t+s <= cfg["total_cap"], "Budget overflow")
        require(t+s == b["bell"] == b["inverse"] and b["teacher_cx"] == 32*t and
                b["student_cx"] == 8*(s+t+s) and b["bell_cx"] == 6*(t+s), "Gate balance")
        require(np.shape(p["weights"]) == (4, 16) and np.isfinite(p["weights"]).all(), "Weights")
        now = [t, s, p["updates"]]
        require(all(x <= y for x, y in zip(last, now)) and
                all(0 <= x <= y for x, y in zip(p["paid"], (t, s))), "Prefix")
        last = now
        for i, count in enumerate((t, s)):
            h = {int(k): v for k, v in b["hist"][i].items()}
            d = b["detail"][i]
            require(all(0 <= k <= cfg["uses_per_event_max"] and v > 0 for k, v in h.items()), "Replay")
            require(sum(h.values()) == b["handles"][i] and sum(k*v for k,v in h.items()) == count and
                    b["used"][i] == b["handles"][i]-h.get(0, 0) and
                    b["replay"][i] == count-b["used"][i], "Handle balance")
            require(d["screen"]+d["shift"]+d["table"] == count and
                    d["over"] <= d["rejected"] <= d["proposals"]-d["pending"], "Measurement balance")
        if job.method in ("ot", "dot"):
            require(p["paid"] == [p["updates"] * 320, 0 if job.method == "ot" else p["updates"] * 320],
                    "OT plan cost")
            require(job.method != "ot" or s == 0, "OT used student reference")
        require(len(p["panels"]) == rule["panels"] and all(
            len(a["counts"]) == 4 and min(a["counts"]) >= 0 and sum(a["counts"]) <= rule["student_draws"]
            for a in p["panels"]), "Panel counts")
        for name, val in aggregate(p["panels"], rule).items():
            require(p[name] == val, "Panel mismatch")
    require(row["outcome"] == outcome(points, cfg), "Incorrect endpoint")


def load_row(path, sig, job, cfg):
    obj = read(path)
    require(obj["sha256"] == digest([sig, job.key, obj["row"]]), f"Invalid receipt: {path}")
    audit(job, obj["row"], cfg)
    return obj["row"]


def prepare_worker(ready):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    mats = matrices(np.zeros((2, 16)), 3).reshape(2, -1)
    probabilities(mats, mats, np.arange(2), False, 8)
    ready.put(os.getpid())


def start_pool(n, timeout, bar):
    from queue import Empty
    ctx = mp.get_context("spawn")
    ready = ctx.Queue()
    pool = ctx.Pool(n, initializer=prepare_worker, initargs=(ready,))
    try:
        deadline = perf_counter()+timeout
        for _ in range(n):
            while True:
                try:
                    ready.get(timeout=.3)
                    break
                except Empty:
                    require(perf_counter() < deadline, "Worker startup timeout")
                    bar.show()
        return pool
    except BaseException:
        pool.terminate()
        pool.join()
        raise
    finally:
        ready.close()


def worker(args):
    j, cfg, cuda = args
    t0 = perf_counter()
    points = train(j, cfg)
    t1 = perf_counter()
    if not cuda:
        score(j, points, cfg)
    return j, points, t1-t0, perf_counter()-t1


def stage(folder, sig, schedule, cfg, pool, cuda, verify=False, monitor=None):
    """Schedule only missing paths, return rows in stable order even with unordered workers."""
    if not verify:
        folder.mkdir(exist_ok=True)
    names = {job.key for job in schedule}
    require(len(names) == len(schedule) and all(p.stem in names for p in folder.glob("*.json")), "Foreign jobs")
    missing, cached = [], {}
    for j in schedule:
        path = folder / (j.key+".json")
        if path.exists():
            cached[j.key] = load_row(path, sig, j, cfg)
        else:
            missing.append(j)
    if verify:
        require(not missing, f"Missing {len(missing)} paths in {folder}")
    train_s = score_s = save_s = 0.
    if missing:
        ready = monitor or Progress(folder.name, len(schedule), cached=len(cached))
        try:
            batches = pool.imap_unordered(worker, [(j,cfg,cuda) for j in missing], chunksize=1)
            deadline = perf_counter()+cfg["timeout_s"]
            for _ in missing:
                while True:
                    try:
                        j, points, ts, ss = batches.next(.3)
                        break
                    except mp.TimeoutError:
                        require(perf_counter() < deadline, "No completed worker within timeout")
                        ready.show()
                deadline = perf_counter()+cfg["timeout_s"]
                train_s += ts
                start = perf_counter()
                if cuda:
                    score(j, points, cfg, True)
                score_s += ss + perf_counter()-start
                start = perf_counter()
                row = dict(job=asdict(j), points=points, outcome=outcome(points, cfg))
                audit(j, row, cfg)
                path = folder / (j.key+".json")
                publish(path, dict(row=row, sha256=digest([sig, j.key, row])))
                cached[j.key] = load_row(path, sig, j, cfg)
                save_s += perf_counter()-start
                ready.advance()
        except BaseException as exc:
            if not monitor:
                ready.show("stopped" if isinstance(exc, KeyboardInterrupt) else "failed")
            raise
        if not monitor:
            ready.show("OK")
    elif not monitor:
        print(f"{folder.name} {len(cached)}/{len(schedule)} verified", flush=True)
    return [cached[j.key] for j in schedule], dict(worker_train_s=train_s, score_s=score_s, io_s=save_s)


def report(rows, cfg, lock, evaluation):
    output = io.StringIO(newline="")
    writer = None
    for row in rows:
        for p in row["points"]:
            bill = p["bill"]
            flat = {**row["job"], **{k:p[k] for k in ("axis","cap","updates","S","D1_sq","D2_sq",
                                                     "modes","uncovered","hit")},
                    **{f"mode_{i}":count for i,count in enumerate(p["counts"])},
                    "S_pass":p["S"] <= cfg["score"]["max_S"], "covered":p["modes"] == 4,
                    **{k:bill[k] for k in ("teacher","student","inverse","bell","teacher_cx","student_cx","bell_cx")},
                    "teacher_opened":bill["handles"][0], "teacher_used":bill["used"][0],
                    "teacher_replay":bill["replay"][0], "uncommitted":bill["bell"]-sum(p["paid"]),
                    "teacher_peak":max(map(int, bill["hist"][0]), default=0),
                    "teacher_rejected":bill["detail"][0]["rejected"],
                    "teacher_retry":bill["detail"][0]["retry"],
                    "teacher_pending":bill["detail"][0]["pending"],
                    "deploy_cx":8, "logical_2q_depth":8, **row["outcome"]}
            for cut, val in flat.pop("diagnostic").items():
                flat[f"C_at_{cut}"] = val
            if writer is None:
                writer = csv.DictWriter(output, fieldnames=list(flat))
                writer.writeheader()
            writer.writerow(flat)
    totals = {k: sum(r["points"][-1]["bill"][k] for r in rows)
              for k in ("teacher","student","inverse","bell","teacher_cx","student_cx","bell_cx")}
    totals.update(paths=len(rows), scored_snapshots=sum(len(r["points"]) for r in rows))
    totals["student_score_draws"] = totals["scored_snapshots"]*cfg["score"]["student_draws"]*cfg["score"]["panels"]
    for key, val in (("paths", "paths"), ("teacher","teacher_forwards_max"), ("bell","reads_max"),
                     ("scored_snapshots","scored_snapshots_max"), ("student_score_draws","student_score_draws_max")):
        require(totals[key] <= cfg["budget"][val], "Study budget")
    results = compare(evaluation, cfg) if evaluation else dict(verdict="stopped_at_tuning")
    return dict(split=cfg["split"], **lock, **results, ledger=totals), output.getvalue().encode()


def study(folder, info, cfg, pool=None, verify=False):
    sig = digest(info)
    cuda = info["backend"] == "cuda"
    publish(folder/"manifest.json", info, verify)
    tune, _ = stage(folder/"tune", sig, jobs(cfg, "tune"), cfg, pool, cuda, verify)
    lock = select(tune, cfg)
    publish(folder/"lock.json", lock, verify)
    print("Locked", lock["choices"], "zero hits", lock["zero_hits"], flush=True)
    evaluation = []
    if not lock["zero_hits"]:
        evaluation, _ = stage(folder/"eval", digest([sig,lock]), jobs(cfg,"eval",lock), cfg, pool, cuda, verify)
    else:
        require(not (folder/"eval").exists(), "Evaluation disabled by gate")
    summary, csv = report(tune+evaluation, cfg, lock, evaluation)
    publish(folder/"curves.csv", csv, verify)
    publish(folder/"summary.json", summary, verify)
    return summary


def run(cfg, info, verify):
    timing = ROOT/"timing"/digest(info)[:16]
    trial = read(timing/"selection.json")
    require(trial["inputs"] == info and trial["sha256"] == digest(trial["evidence"]), "Invalid calibration")
    choice = trial["evidence"]["choice"]
    n, cuda = choice["workers"], choice["backend"] == "cuda"
    require(n in cfg["bench"]["processes"] and choice["backend"] in ("cuda","cpu"), "Unmeasured configuration")
    info.update(backend=choice["backend"], workers=n)
    if cuda:
        info["torch"] = version("torch")
        require(info["torch"] == trial["evidence"]["torch"], "CUDA environment changed")
    folder = ROOT/digest(info)[:16]
    print(f"NATIVE-036 | {n}x1 {info['backend']} | {folder}", flush=True)
    if not verify and not (folder/"summary.json").exists():
        folder.mkdir(parents=True, exist_ok=True)
        with Progress("Warm", 1) as bar:
            if cuda:
                import torch
                torch.set_num_threads(1)
                torch.cuda.init()
            pool = start_pool(n, cfg["timeout_s"], bar)
            bar.advance()
        with pool:
            study(folder, info, cfg, pool)
    summary = study(folder, info, cfg, verify=True)
    for m, i in summary["choices"].items():
        arm = summary["tuning"][m][i]
        print(f"Tune {m} #{i}   S-only {arm['S_only']}/{arm['paths']}   "
              f"coverage-only {arm['modes_only']}/{arm['paths']}   joint {arm['A']}/{arm['paths']}")
    print(summary["verdict"], summary["ledger"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "bench", "run", "verify"))
    args = parser.parse_args()
    start = perf_counter()
    try:
        spec, manifest = inputs()
        if args.action in ("check","bench"):
            import ensemble_audit
            ensemble_audit.main(sys.modules[__name__], spec, manifest, args.action)
        else:
            run(spec, manifest, args.action == "verify")
    except KeyboardInterrupt:
        sys.exit(f"Stopped after {clock(perf_counter()-start)}. Rerun to resume.")
    except Exception:
        print(f"Failed after {clock(perf_counter()-start)}", file=sys.stderr, flush=True)
        raise
    print(f"OK | {clock(perf_counter()-start)}", flush=True)
