"""Run/check/benchmark/verify NATIVE-023 from any working directory."""
import argparse
from importlib.metadata import version
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import signal
import sys
from tempfile import TemporaryDirectory, NamedTemporaryFile
import time

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS",
             "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import run as io
from curve_progress import Progress
import scaling_analysis as analysis

sys.path.insert(0, str(io.ROOT/"experiments"))
from scale_chain import Panels, diagnostic, advance

SPEC = io.ROOT/"research/protocols/NATIVE-023.json"


def manifest(spec):
    return dict(card=spec["card"], spec=spec, python=platform.python_version(), cpu=platform.machine(),
                packages={k: version(k) for k in spec["packages"]},
                files={p: io.digest(io.project_file(p).read_bytes()) for p in spec["files"]})


def atomic(path, data):
    with NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as tmp:
        tmp.write(data)
        tmp.flush()
        os.fsync(tmp.fileno())
        name = tmp.name
    os.replace(name, path)


def check_bill(b, n):
    p, q, total = b["teacher"], b["student"], b["inverse"]
    if (p+q != total or min(p, q, b["rejected"], *b["handles"], *b["over_cap"]) < 0
            or not 0 <= b["max_replay"] <= 128 or p > 128*b["handles"][0]
            or b["teacher_cx"] != 4*(n-1)*p or b["student_cx"] != 4*(n-1)*(q+total)
            or b["bell_cx"] != 2*n*total):
        raise ValueError("Unbalanced meter")


def audit(spec, n, rule, state):
    if rule == "diag":
        for key in ("sweep", "frozen"):
            check_bill(state[key], n)
            b = state[key]
            steps = 6*n-2 if key == "sweep" else spec["blocks"]*spec["repeats"]
            if sum(b["handles"])-b["rejected"] != 64*steps:
                raise ValueError("Incomplete accepted batch")
        if (state["sweep"]["inverse"]+state["frozen"]["inverse"] > spec["diagnostic_limit"]
                or len(state["initial"]) != 2 or len(state["oracle"]) != 2
                or not 0 < state["spread"] <= 1 or not 0 <= state["initial_f"] <= 1
                or any(x[1] != 256*spec["blocks"]*spec["repeats"] for x in state["shifts"])):
            raise ValueError("Invalid diagnostic")
        return True
    check_bill(state["paid"], n)
    check_bill(state["executed"], n)
    b = state["paid"]
    steps = state["updates"]
    if rule == "qdm":
        if sum(b["handles"])-b["rejected"] != 64*steps or b["inverse"] < 512*steps:
            raise ValueError("QDM accepted counts")
    elif b["inverse"] != 192*steps or b["student"] or b["handles"] != [4*steps, 0]:
        raise ValueError("OT step cost")
    caps = spec["budgets"]
    scores = state["scores"]
    length = len(scores)
    m = 6*n-2
    if (not 1 <= length <= len(caps) or state["executed"]["inverse"] != caps[length-1]
            or any(state["executed"][k] < b[k] for k in ("teacher", "student", "inverse"))
            or np.shape(scores) != (length, 2) or sorted(state["order"]) != list(range(m))
            or np.shape([state[k] for k in ("weights", "first", "second")]) != (3, 4, m)
            or len(state["rng"]) != 6 or len(state["path"]) != length):
        raise ValueError("Invalid training state")
    for i, point in enumerate(state["path"]):
        check_bill(point["executed"], n)
        check_bill(point["paid"], n)
        if (point["executed"]["inverse"] != caps[i] or point["paid"]["inverse"] > caps[i]
                or point["updates"] > steps):
            raise ValueError("Bad budget path")
    if any(state["path"][-1][k] != state[k] for k in ("paid", "executed", "updates")):
        raise ValueError("Endpoint accounting mismatch")
    index = analysis.hit(scores, spec["epsilon"])
    if index is not None and index != length-2:
        raise ValueError("Continued after confirmation")
    return index is not None or length == len(caps)


def receipt(folder, key):
    n, teacher, rule = key
    return folder/f"n{n:02}-t{teacher:03}-{rule}.json"


def load(folder, sig, spec, key):
    file = receipt(folder, key)
    if not file.is_file():
        return None, False
    item = io.read(file)
    body = item["body"]
    if (body["signature"] != sig or body["key"] != list(key)
            or io.digest(io.canonical(body)) != item["sha256"]):
        raise ValueError(f"Damaged receipt {file}")
    state = body["state"]
    return state, audit(spec, key[0], key[2], state)


def save(folder, sig, key, state):
    body = dict(signature=sig, key=list(key), state=state)
    atomic(receipt(folder, key), io.canonical(dict(body=body, sha256=io.digest(io.canonical(body)))))


def task(args):
    folder, sig, spec, key = args
    n, t, rule = key
    seed = (spec["seed"], n, t)
    state, done = load(folder, sig, spec, key)
    if done:
        return None
    prior = state["seconds"] if state else 0.
    start = time.perf_counter()
    panel = Panels(spec, seed, n)
    duration, scoring, reads = 0., 0., 0
    if rule == "diag":
        state = diagnostic(spec, seed, n, panel)
        state["seconds"] = time.perf_counter()-start
        audit(spec, n, rule, state)
        save(folder, sig, key, state)
        reads = state["sweep"]["inverse"]+state["frozen"]["inverse"]
    else:
        scores = [] if state is None else state["scores"]
        path = [] if state is None else state["path"]
        previous = 0 if state is None else state["executed"]["inverse"]
        for cap in spec["budgets"][len(scores):]:
            stamp = time.perf_counter()
            state = advance(spec, seed, n, rule, cap, state)
            duration += time.perf_counter()-stamp
            stamp = time.perf_counter()
            scores.append(panel.score(np.asarray(state["weights"])))
            path.append({k:state[k] for k in ("paid", "executed", "updates")})
            state.update(scores=scores, path=path, seconds=prior+time.perf_counter()-start)
            done = audit(spec, n, rule, state)
            save(folder, sig, key, state)
            scoring += time.perf_counter()-stamp
            if done:
                break
        reads = state["executed"]["inverse"]-previous
    return dict(n=n, t=t, rule=rule, reads=reads, train=duration, score=scoring,
                elapsed=time.perf_counter()-start)


def init_worker():
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def jobs(spec, sizes):
    return [(n, t, rule) for n in sizes for t in range(spec["teachers"]) for rule in ("diag", "qdm", "ot")]


def stage(pool, folder, sig, spec, sizes, label):
    keys = jobs(spec, sizes)
    todo, times, weights = [], [], {}
    for key in keys:
        prev, done = load(folder, sig, spec, key)
        if done:
            continue
        remaining = 1 if prev is None else 1-prev["executed"]["inverse"]/spec["budgets"][-1]
        weights[key] = (1+key[0]/10)*{"diag":.09, "ot":.50, "qdm":1.}[key[2]]*remaining
        todo.append((folder, sig, spec, key))
    todo.sort(key=lambda arg:weights[arg[-1]], reverse=True)
    with Progress(label, len(keys), len(keys)-len(todo), sum(weights.values())) as bar:
        it = pool.imap_unordered(task, todo)
        while True:
            try:
                result = it.next(.3)
            except mp.TimeoutError:
                bar.show()
                continue
            except StopIteration:
                break
            times.append(result)
            bar.advance(weight=weights[(result["n"], result["t"], result["rule"])])
    return times


def collect(folder, sig, spec, sizes):
    records = []
    for n in sizes:
        for t in range(spec["teachers"]):
            row = dict(n=n, t=t)
            for rule in ("diag", "qdm", "ot"):
                key = n, t, rule
                state, done = load(folder, sig, spec, key)
                if not done:
                    raise ValueError(f"Missing or partial receipt {key}")
                row[rule] = state
            records.append(row)
    return records


def publish(folder, file, value, verify):
    path = folder/file
    if verify:
        if io.canonical(io.read(path)) != io.canonical(value):
            raise ValueError(f"Cannot reproduce {file}")
    else:
        io.publish(path, value)


def analyze(folder, sig, spec, verify=False):
    with Progress("Verify and summarize" if verify else "Build results", 5) as bar:
        train = collect(folder, sig, spec, spec["fit"])
        lock = analysis.freeze(spec, train)
        publish(folder, "prediction-lock.json", lock, True)
        bar.advance()
        records = train+collect(folder, sig, spec, spec["predict"])
        bar.advance()
        summary = analysis.summarize(spec, records, lock)
        publish(folder, "summary.json", summary, verify)
        bar.advance()
        path = folder/"summary.md"
        body = analysis.report(spec, summary, lock).encode("utf-8")
        if verify:
            if path.read_bytes() != body:
                raise ValueError("Report differs from receipts")
        else:
            atomic(path, body)
        bar.advance()
        plot = folder/"scaling.png"
        if verify:
            if not plot.is_file() or io.digest(plot.read_bytes()) != io.read(folder/"plot.json")["sha256"]:
                raise ValueError("Missing or changed plot")
        else:
            data = analysis.plot(spec, summary, lock)
            atomic(plot, data)
            atomic(folder/"plot.json", io.canonical(dict(sha256=io.digest(data))))
        bar.advance()
    return summary


def execute(folder, info, workers, verify=False):
    sig, spec = io.digest(io.canonical(info)), info["spec"]
    if verify:
        publish(folder, "manifest.json", info, True)
        return analyze(folder, sig, spec, True)
    folder.mkdir(parents=True, exist_ok=True)
    publish(folder, "manifest.json", info, False)
    start = time.perf_counter()
    def status(name):
        atomic(folder/"status.json", io.canonical(dict(state=name, elapsed=time.perf_counter()-start,
                                                       workers=workers, signature=sig)))
    try:
        status("fit")
        with mp.get_context("spawn").Pool(workers, initializer=init_worker) as pool:
            stage(pool, folder, sig, spec, spec["fit"], "Fit sizes")
            train = collect(folder, sig, spec, spec["fit"])
            lock = analysis.freeze(spec, train)
            publish(folder, "prediction-lock.json", lock, False)
            status("predict")
            stage(pool, folder, sig, spec, spec["predict"], "Held-out sizes")
        status("analysis")
        result = analyze(folder, sig, spec)
        analyze(folder, sig, spec, True)
        status("verified")
        return result
    except BaseException as exc:
        status("interrupted" if isinstance(exc, KeyboardInterrupt) else "failed")
        raise


def benchmark(folder, info, workers):
    s = info["spec"]
    sizes = s["fit"]+s["predict"]
    spec = dict(s, seed=s["bench_seed"], teachers=4, budgets=[32768, 131072, 262144], epsilon=-100.)
    sig = io.digest(io.canonical(info))
    with TemporaryDirectory(dir=folder, prefix="timing-") as tmp:
        root = Path(tmp)
        start = time.perf_counter()
        with mp.get_context("spawn").Pool(workers, initializer=init_worker) as pool:
            # Prime each process before timing to separate startup from sustained work.
            with Progress("Warmup", workers) as bar:
                it = pool.imap_unordered(warmup, range(4*workers))
                seen = set()
                while len(seen) < workers:
                    try:
                        pid = it.next(.3)
                    except mp.TimeoutError:
                        bar.show()
                        continue
                    except StopIteration:
                        break
                    if pid not in seen:
                        seen.add(pid)
                        bar.advance()
                list(it)
            begin = time.perf_counter()
            times = stage(pool, root, sig, spec, sizes, "Benchmark")
            wall = time.perf_counter()-begin
            collect(root, sig, spec, sizes)
        if len(times) != 3*len(sizes)*spec["teachers"]:
            raise ValueError("Missing benchmark receipts")
        # Include startup-independent overhead, panels, receipts and diagnostics.
        def estimate(qcap, ocap):
            work = 0.
            for j in times:
                if j["rule"] == "diag":
                    work += j["elapsed"]
                    continue
                cap = qcap if j["rule"] == "qdm" else ocap
                snapshots = sum(v <= cap for v in s["budgets"])
                work += (j["elapsed"]-j["train"]-j["score"]+j["train"]*cap/j["reads"]
                         +j["score"]*snapshots/len(spec["budgets"]))
            return work*s["teachers"]/spec["teachers"]*wall/sum(j["elapsed"] for j in times)+begin-start
        cap = s["budgets"][-1]
        record = dict(signature=sig, workers=workers, bench=spec, setup=begin-start, measured=wall,
                      reads=sum(t["reads"] for t in times), full_seconds=estimate(cap, cap),
                      qdm_1m_ot_full_seconds=estimate(1048576, cap), both_1m_seconds=estimate(1048576, 1048576),
                      durations=times)
        path = folder/f"{sig[:16]}-{time.time_ns()}.json"
        io.publish(path, record)
        print(path)
        print({k: v for k, v in record.items() if k not in ("durations", "bench")})


def warmup(i):
    from scale_chain import distance, paired
    a = np.zeros((2, 10))
    paired(a, a, 2)
    distance(a, a, 2, True)
    time.sleep(.08)
    return os.getpid()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "bench", "run", "verify"))
    parser.add_argument("--workers", type=int)
    arg = parser.parse_args()
    spec = io.read(SPEC)
    workers = spec["workers"] if arg.workers is None else arg.workers
    if workers < 1:
        parser.error("workers must be positive")
    info = manifest(spec)
    root = io.ROOT/"runs"/spec["card"]
    sig = io.digest(io.canonical(info))
    print(f"{arg.action} {spec['card']} {sig[:16]} | CPU x{workers}", flush=True)
    if arg.action in ("bench", "check"):
        folder = root/"timing"
        folder.mkdir(parents=True, exist_ok=True)
        if arg.action == "bench":
            benchmark(folder, info, workers)
        else:
            import scaling_checks
            scaling_checks.run(sys.modules[__name__], info, folder)
        return
    folder = root/sig[:16]
    result = execute(folder, info, workers, arg.action == "verify")
    print(result["comparison"]["decision"], folder/"summary.md", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Interrupted. Rerun the same command to resume.")
