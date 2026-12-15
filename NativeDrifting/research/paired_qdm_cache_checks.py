"""Reproduce the 320-path boundary with timing seeds, never confirmation seeds."""
from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter, time_ns
from unittest.mock import patch

import paired_qdm_jobs as pair
import paired_qdm_cache as cache
from paired_qdm_bench import measure_memory
from paired_qdm_jobs import Progress, cj, fs, io, old
from curve_score import backend


def pipeline(workers):
    pattern = pair.templates()
    original = io.read(io.ROOT/"research/notes/NATIVE-028-ready.json")
    grader = fs.Grader(backend("cuda"), 2000000)
    spec = dict(teacher_cap=65536, source="unused")
    timing = pair.ROOT/"timing"
    files = [Path(pair.__file__), Path(cache.__file__), Path(__file__)]
    result = dict(workers=workers, seed=pair.TIMING, source=pair.SOURCE,
                  files={p.name:io.digest(p.read_bytes()) for p in files}, blocks=[],
                  min_free_gib=100., peak_rss_gib=0.)
    stop = Event()
    monitor = Thread(target=measure_memory, args=(stop, result), daemon=True)
    monitor.start()
    try:
        with pair.EventCache() as arena, cj.pool(workers) as pool:
            for i in range(3):
                jobs = pair.jobs_for(pattern, pair.TIMING, start=2*i)
                with TemporaryDirectory(dir=timing) as tmp:
                    directory = Path(tmp)
                    start = perf_counter()
                    norms = old.denominators(directory, jobs, pool)
                    with Progress(f"Block {i+1}/3 x{workers}", len(jobs)) as bar:
                        stat = pair.process(directory, "timing", spec, jobs, pool, grader,
                                            norms, bar, cache=arena)
                    with Progress("Readback", len(jobs)) as bar:
                        rows = []
                        for j in jobs:
                            row = pair.load_row(directory/(j.key+".json"), "timing", j, spec)
                            rows.append(old.signature(row))
                            bar.advance()
                    stat.update(wall_s=perf_counter()-start, sha256=old.signature(rows),
                                cuda_mib=grader.torch.cuda.max_memory_allocated()/2**20)
                    if i == 0:
                        slots = arena.slots.copy()
                        if stat["sha256"] != original["checks"]["batch_sha256"]:
                            raise ValueError("Pre-fix and post-fix receipts differ")
                    if slots != arena.slots or arena.disabled or stat["saved"] != 160:
                        raise ValueError("Persistent cache failed")
                    result["blocks"].append(stat)
                    print(stat, flush=True)
    finally:
        stop.set()
        monitor.join()
    io.publish(timing/f"persistent-{time_ns()}.json", result)


def mapping_failure(*args, **kwargs):
    raise OSError(1450, "test worker mapping failure")


def faults():
    pattern = [replace(j, budgets=(2048, 8192)) for j in pair.templates()
               if j.cell == 9 and j.replica == 0 and j.k == 4]
    jobs = pair.jobs_for(pattern, pair.CHECK, count=1)
    spec = dict(teacher_cap=512, source="unused")
    with patch.object(cache, "SharedMemory", mapping_failure), pair.EventCache(2048) as arena:
        arena.allocate()
        if not arena.disabled or arena.slots:
            raise ValueError("Allocation fallback failed")
    with pair.EventCache(2048) as arena, cj.pool(2) as pool:
        # A non-existent mapping exercises the actual child process failure branch.
        arena.allocate()
        if arena.disabled:
            raise ValueError("Small allocation failed")
        slots = arena.slots.copy()
        reference = [pair.fj.train((j, spec, None))[1] for j in jobs]
        valid = arena.prepare(jobs, pool, Progress)
        for j, ref in zip(jobs, reference):
            handle = valid[pair.fj.exchange.key(j)]
            for fail in (False, True):
                name = ("missing_" if fail else "") + handle[0]
                (_, actual, _), missed = pool.apply(cache.train_one, ((j, spec, (name, handle[1])),))
                if missed != fail or actual != ref:
                    raise ValueError("Cache and on-demand training differ")
        arena.slots = [("missing_"+name, n) for name, n in slots]
        if arena.prepare(jobs, pool, Progress) or not arena.disabled:
            raise ValueError("A partially initialized cache was published")
        if arena.prepare(jobs, pool, Progress):
            raise ValueError("Disabled cache was reused")
    print("OK: allocation, fill and training mapping failures, exact uncached equivalence")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--faults", action="store_true")
    args = parser.parse_args()
    faults() if args.faults else pipeline(args.workers)
