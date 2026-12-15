"""Independent teacher blocks with the two fixed NATIVE-024 optimizers."""
from contextlib import nullcontext
from dataclasses import replace
from time import perf_counter

import fair_baselines as fb
from fair_jobs import cj, io, old
import fair_jobs as fj
import fair_scores as fs
from curve_progress import Progress
from paired_qdm_cache import EventCache, train_one


ROOT = io.ROOT / "runs/NATIVE-028"
SOURCE = "e0fb1eb7a2b00a48e913c5e01d145e5291cb2bde5bf53c6f084c73364d05a430"
LOCK = fj.ROOT / SOURCE[:16] / "lock.json"
LOCK_HASH = "50bec1e77056cd873e0cdf548678d61e26b8a317531762de8960601d687d3646"
TIMING = 280434
CHECK = 280535
BLOCK = 2
CAPS = [65536, 131072, 196608, 262144, 524288, 1048576]


def templates():
    base = io.read(io.ROOT / fj.SPEC)
    if old.signature(fj.manifest(base)) != SOURCE or io.digest(LOCK.read_bytes()) != LOCK_HASH:
        raise ValueError("NATIVE-024 implementation, environment or optimizer lock changed")
    lock = io.read(LOCK)
    if lock["challenger"] != "exp":
        raise ValueError("Wrong comparison")
    # Build one template per configuration. Never import a development trajectory.
    spec = dict(base, methods=["qdm", "exp"], test="bench", teachers=1, caps=CAPS)
    jobs = fj.jobs_for(spec, "eval", lock)
    if len(jobs) != 80 or any(j.saved for j in jobs):
        raise ValueError("Incomplete templates or reused development data")
    return jobs


def jobs_for(pattern, root, start=0, count=BLOCK):
    return [replace(j, base=root, instance=i) for j in pattern for i in range(start, start+count)]


def clear_panels(grader):
    for func in (grader.target, grader.cross_data, grader.design):
        func.cache_clear()


def load_row(path, sig, j, spec):
    row = fj.cached(path, sig, j, spec)
    if row["teacher_point"] is None:
        raise ValueError("Missing teacher-budget snapshot: " + j.key)
    return row


class CacheProgress:
    """Keep cache fills on the outer progress line, including in long runs."""
    def __init__(self, parent, size):
        self.bar, self.size, self.n = parent, size, 0
        self.label = parent.label

    def __enter__(self):
        return self

    def show(self):
        self.bar.label = f"6q cache {100*self.n//self.size}%"
        self.bar.show()

    def advance(self, amount):
        self.n += amount
        self.show()

    def __exit__(self, *args):
        self.bar.label = self.label


def process(folder, sig, spec, jobs, pool, grader, norms, bar, interrupt_at=None, cache=None):
    """Stream one bounded block. No scores or teacher parameters enter workers."""
    def progress(_, total):
        return CacheProgress(bar, total)

    stat = dict(worker_s=0., scoring_s=0., write_s=0., saved=0)
    started = perf_counter()
    try:
        with (EventCache() if cache is None else nullcontext(cache)) as arena:
            handles = arena.prepare(jobs, pool, progress)
            stat["cache_s"] = perf_counter()-started
            stat["cache_events"] = sum(h[1] for h in handles.values())
            tasks = [(j, spec, handles.get(fj.exchange.key(j))) for j in jobs]
            for (j, row, elapsed), missed in cj.consume(pool.imap_unordered(train_one, tasks), bar):
                if missed:
                    arena.disable("worker mapping during training")
                stat["worker_s"] += elapsed
                tick = perf_counter()
                fj.grade(j, row, grader, norms[j.base, j.cell, j.instance], spec)
                stat["scoring_s"] += perf_counter()-tick
                tick = perf_counter()
                fj.audit(j, row, spec)
                if row["teacher_point"] is None:
                    raise ValueError("Teacher snapshot not reached: " + j.key)
                io.publish(folder/(j.key+".json"),
                           dict(row=row, sha256=old.signature([sig, j.stage, j.key, row])))
                stat["write_s"] += perf_counter()-tick
                stat["saved"] += 1
                bar.advance()
                if stat["saved"] == interrupt_at:
                    raise KeyboardInterrupt
    finally:
        clear_panels(grader)
    return stat
