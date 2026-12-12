"""Locked jobs, physical work estimates and bounded hardware calibration."""
from dataclasses import replace
from multiprocessing import get_context, TimeoutError
import signal
import time

import shared_comparison as old
from budget_path import advance
from shared_scoring import spread
from curve_progress import Progress

io = old.io
SPEC = "research/protocols/NATIVE-020.json"
# Relative wall costs for balancing only. No score or budget uses these values.
WEIGHT = [(1.6, .55), (2, .68), (1.6, .85), (2.2, 1.8), (.55, .75),
          (1.7, .85), (3.8, .95), (.9, .72), (4, 1.5), (31, 11)]


def build(spec, test=False):
    source = io.project_file(spec["configuration"])
    if io.digest(source.read_bytes()) != spec["configuration_sha256"]:
        raise ValueError("NATIVE-014 configuration lock changed")
    if old.manifest() != io.read(source.parent/"manifest.json"):
        raise ValueError("NATIVE-014 code or numerical environment has changed")
    old_spec = io.read(io.ROOT/old.SPEC)
    tasks = old.build_jobs(old_spec, "variance", spec["teachers"], spec["replicas"], io.read(source))
    jobs = [replace(j, stage="test" if test else "curve", base=spec["check_seed" if test else "seed"],
                    budgets=tuple(spec["budgets"])) for j in tasks if j.arch == "shared"]
    return sorted(jobs, key=weight, reverse=True)


def weight(j):
    return WEIGHT[j.cell][int(j.rule == "ot")]


def init_worker():
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def pool(n):
    return get_context("spawn").Pool(n, initializer=init_worker)


def consume(iterator, bar):
    while True:
        try:
            yield iterator.next(.3)
        except TimeoutError:
            bar.show()
        except StopIteration:
            return


def normalize(key):
    return key, spread(*key)


def task(args):
    job, cap, state = args
    start = time.perf_counter()
    result = advance(job, cap, state)
    return job, result, time.perf_counter()-start


def benchmark(spec, counts):
    cap = 32768
    jobs = build(dict(spec, teachers=6, replicas=1), test=True)
    for n in counts:
        with pool(n) as p:
            with Progress(f"bench CPU x{n}", len(jobs), work=sum(map(weight, jobs))) as bar:
                # Include sustained 6q throughput. Start the timer after spawn.
                p.map(normalize, [(spec["check_seed"], 4, 0)]*n)
                start = time.perf_counter()
                busy = 0
                for j, state, duration in consume(p.imap_unordered(task, [(j, cap, None) for j in jobs]), bar):
                    if state["executed"]["inverse"] != cap:
                        raise ValueError("Billing failed")
                    bar.advance(weight=weight(j))
                    busy += duration
                dt = time.perf_counter()-start
                rate = cap*len(jobs)/dt
                mins = spec["budgets"][-1]*len(jobs)*spec["teachers"]*spec["replicas"]/6/rate/60
                bar.show(f"{rate:,.0f} reads/s  CPU={busy/dt:.1f}  projected training={mins:.1f} min")
