"""NATIVE-028 hardware comparison. Timing teachers only, temporary receipts."""
from time import perf_counter, time_ns
START = perf_counter()
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread

import paired_qdm_jobs as pair
from paired_qdm_jobs import Progress, cj, fs, io, old
from curve_score import backend
import numpy as np
import psutil
from threadpoolctl import threadpool_limits


def measure_memory(stop, data):
    root = psutil.Process()
    while not stop.is_set():
        try:
            data["min_free_gib"] = min(data["min_free_gib"], psutil.virtual_memory().available/2**30)
            rss = sum(p.memory_info().rss for p in [root, *root.children()])
            data["peak_rss_gib"] = max(data["peak_rss_gib"], rss/2**30)
        except psutil.Error:
            pass
        stop.wait(.25)


def initialize(threads):
    cj.init_worker()
    threadpool_limits(limits=threads, user_api="blas")


def warm(j):
    pair.fj.advance(j, 2048)


def trial(workers, threads, jobs, grader, spec, sig):
    torch = grader.torch
    start = perf_counter()
    result = dict(workers=workers, threads=threads, min_free_gib=100., peak_rss_gib=0.)
    stop = Event()
    monitor = Thread(target=measure_memory, args=(stop, result), daemon=True)
    monitor.start()
    try:
        with TemporaryDirectory(dir=pair.ROOT/"timing") as tmp, cj.get_context("spawn").Pool(
                workers, initializer=initialize, initargs=(threads,)) as pool:
            directory = Path(tmp)
            with Progress(f"Warm x{workers}", workers) as bar:
                for _ in cj.consume(pool.imap_unordered(warm, [jobs[0]]*workers), bar):
                    bar.advance()
            torch.cuda.reset_peak_memory_stats()
            tick = perf_counter()
            result["startup_s"] = tick-start
            norms = old.denominators(directory, jobs, pool)
            result["norm_s"] = perf_counter()-tick
            with Progress(f"Train+score x{workers}", len(jobs)) as bar:
                result.update(pair.process(directory, sig, spec, jobs, pool, grader, norms, bar))
            audit = perf_counter()
            with Progress("Recheck", len(jobs)) as bar:
                hashes = []
                for j in jobs:
                    row = pair.load_row(directory/(j.key+".json"), sig, j, spec)
                    hashes.append(old.signature(row))
                    bar.advance()
            result.update(wall_s=perf_counter()-tick, verify_s=perf_counter()-audit,
                          sha256=old.signature(hashes), peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20,
                          bytes=sum(p.stat().st_size for p in directory.glob("*.json")))
    finally:
        stop.set()
        monitor.join()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("configs", nargs="+", help="processes x BLAS threads, e.g. 12x1")
    args = parser.parse_args()
    jobs = pair.jobs_for(pair.templates(), pair.TIMING)
    spec = dict(teacher_cap=65536, source="unused")
    out = pair.ROOT/"timing"
    out.mkdir(parents=True, exist_ok=True)
    inputs = dict(source=pair.SOURCE, seed=pair.TIMING, paths=len(jobs), caps=pair.CAPS,
                  files={p.name:io.digest(p.read_bytes()) for p in [Path(pair.__file__), Path(__file__)]})
    sig = old.signature(inputs)
    with Progress("CUDA FP64", 1) as bar:
        grader = fs.Grader(backend("cuda"), 2000000)
        j = jobs[0]
        grader.score(j, np.zeros((j.k, 34)), 1.)
        pair.clear_panels(grader)
        bar.advance()
    init = perf_counter()-START
    previous = None
    for i, config in enumerate(args.configs):
        workers, threads = map(int, config.split("x"))
        print(f"Timing {i+1}/{len(args.configs)} | {config}", flush=True)
        result = trial(workers, threads, jobs, grader, spec, sig)
        io.publish(out/f"bench-{time_ns()}.json", dict(**inputs, init_s=init, **result))
        print(result, flush=True)
        if previous and result["sha256"] != previous:
            raise ValueError("Hardware configuration changed results")
        previous = result["sha256"]


if __name__ == "__main__":
    main()
