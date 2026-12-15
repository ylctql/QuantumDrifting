"""Optional NATIVE-028 event prefixes. One reusable segment per teacher/replica."""
from contextlib import ExitStack
from functools import lru_cache
from multiprocessing.shared_memory import SharedMemory
from multiprocessing.util import Finalize
import sys

import fair_jobs as fj
import numpy as np
import psutil

exchange = fj.exchange
WIDTH = len(exchange.triangle(6)[0])
ROW_BYTES = WIDTH * np.dtype(np.complex128).itemsize
SLOTS = 4
MAX_EVENTS = 131072


@lru_cache(maxsize=SLOTS)
def attach(name):
    # A failed attachment is local to this worker. Never retry it for every tile.
    try:
        mem = SharedMemory(name=name)
    except (OSError, MemoryError):
        return None
    Finalize(None, mem.close, exitpriority=10)
    return mem


def array(handle):
    name, length = handle
    mem = attach(name)
    if mem is None:
        return None
    return np.ndarray((length, WIDTH), np.complex128, buffer=mem.buf)


def fill(task):
    seed, handle, start, count = task
    x = array(handle)
    if x is None:
        return 0
    # Same 256-event tiles, PCG64 offsets and sector ordering as NATIVE-024.
    rng = exchange.rng_for(*seed, 2, 0)
    rng.bit_generator.advance(start*6)
    src = exchange.ExchangeBlocks(exchange.teacher_for(*seed[:3]))
    x[start:start+count] = np.take(src.draw(rng, count), exchange.triangle(6)[0], axis=1)
    return count


def train_one(task):
    j, spec, handle = task
    prefix = array(handle) if handle else None
    if prefix is not None:
        prefix.flags.writeable = False
    # No cache is an ordinary, deterministic path in SymmetricExchange.draw.
    return fj._train(j, spec, None, None, prefix), handle is not None and prefix is None


class EventCache(ExitStack):
    """The parent owns the segments for the pool lifetime. Refill only at barriers."""
    def __init__(self, limit=MAX_EVENTS):
        super().__init__()
        self.limit = min(limit, MAX_EVENTS)
        self.slots = []
        self.disabled = False
        self.count = 0

    def disable(self, reason):
        if not self.disabled:
            print(f"\n6q cache unavailable ({reason}). Continuing with on-demand events.",
                  file=sys.stderr, flush=True)
        self.disabled = True

    def allocate(self):
        free = psutil.virtual_memory().available
        room = max(0, free-(5 << 30))//2
        count = min(self.limit, room//(SLOTS*ROW_BYTES))
        count -= count % 256
        while count >= 512:
            with ExitStack() as trial:
                slots = []
                try:
                    for _ in range(SLOTS):
                        mem = SharedMemory(create=True, size=count*ROW_BYTES)
                        trial.callback(mem.unlink)
                        trial.callback(mem.close)
                        slots.append((mem.name, count))
                except (OSError, MemoryError):
                    count = (count//512)*256
                    continue
                self.enter_context(trial.pop_all())
                self.slots, self.count = slots, count
                return
        self.disable("allocation")

    def prepare(self, jobs, pool, progress):
        if self.disabled:
            return {}
        seeds = [exchange.key(j) for j in jobs if j.cell == 9]
        keys = sorted(set(seeds))
        if not keys or len(seeds) < 2*len(keys):
            return {}
        if len(keys) > SLOTS:
            raise ValueError("Unexpected number of 6q teacher streams")
        if not self.slots:
            self.allocate()
        if self.disabled:
            return {}
        handles = dict(zip(keys, self.slots))
        work = [(k, h, start, 256) for k, h in handles.items()
                for start in range(0, self.count, 256)]
        expected = self.count*len(keys)
        filled = 0
        with progress("6q cache", expected) as bar:
            # Drain every pending writer before discarding a partial cache.
            for n in fj.cj.consume(pool.imap_unordered(fill, work), bar):
                filled += n
                bar.advance(amount=n)
        if filled != expected:
            self.disable("worker mapping during fill")
            return {}
        return handles
