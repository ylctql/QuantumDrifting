"""Bounded process-local views on shared, read-only 6q simulator event prefixes."""
from contextlib import contextmanager
from functools import lru_cache
from multiprocessing.shared_memory import SharedMemory

import numpy as np
import psutil

from budget_path import ExchangeBlocks
from shared_circuits import rng_for
from shared_scoring import teacher_for


@lru_cache(None)
def triangle(n):
    d = 1 << n
    charges = np.array([x.bit_count() for x in range(d)])
    mask = charges[:,None] == charges[None,:]
    idx = np.concatenate([np.flatnonzero(charges==s) for s in range(n+1)])
    # ExchangeBlocks packs sectors in charge order, then in row-major order.
    pairs = np.concatenate([(a[:,None]*d+a).ravel() for s in range(n+1)
                            if len(a := idx[charges[idx]==s])])
    i,j = np.where(np.triu(mask))
    order = np.empty(d*d,np.int64)
    order[pairs] = np.arange(len(pairs))
    return order[i*d+j], i*d+j, j*d+i, i!=j


class SymmetricExchange(ExchangeBlocks):
    """Real symmetric H gives U^T=U. Store one copy of each nonzero pair."""
    def __init__(self, teacher, prefix, offset, dense):
        super().__init__(teacher)
        self.pos, self.hi, self.lo, self.off = triangle(self.n)
        self.prefix = prefix
        self.offset = offset
        self.dense = dense

    def pack(self, queries):
        a = queries.reshape(len(queries),-1)
        return np.take(a,self.hi,axis=1)+np.take(a,self.lo,axis=1)*self.off

    def draw(self, rng, size):
        start = self.offset
        self.offset += size
        if self.prefix is not None and self.offset <= len(self.prefix):
            # Only the simulator state is cached. Still advance exactly the same
            # uniform field draws; the meter samples and charges every Bell bit.
            rng.random((size,self.n))
            a = self.prefix[start:self.offset]
        else:
            a = np.take(super().draw(rng,size),self.pos,axis=1)
        if not self.dense:
            return a
        full = np.zeros((size,1 << (2*self.n)),complex)
        full[:,self.hi] = full[:,self.lo] = a
        return full.reshape(size,1<<self.n,1<<self.n)


def key(job):
    return job.base, job.cell, job.instance, job.replica


@contextmanager
def view(handle):
    if handle is None:
        yield None
        return
    name,offset,length = handle
    memory = SharedMemory(name=name)
    try:
        x = np.ndarray((length,len(triangle(6)[0])),complex,buffer=memory.buf,offset=offset)
        x.flags.writeable = False
        yield x
    finally:
        memory.close()


def fill(args):
    seed,handle,start,count = args
    name,offset,length = handle
    rng = rng_for(*seed,2,0)
    # SeedSequence -> PCG64, one 64-bit word per double.
    rng.bit_generator.advance(start*6)
    source = ExchangeBlocks(teacher_for(*seed[:3]))
    memory = SharedMemory(name=name)
    try:
        x = np.ndarray((length,len(triangle(6)[0])),complex,buffer=memory.buf,offset=offset)
        x[start:start+count] = np.take(source.draw(rng,count),triangle(6)[0],axis=1)
    finally:
        memory.close()
    return count


@contextmanager
def cache(jobs, pool, progress, consume, *, limit=None):
    keys = sorted({key(j) for j in jobs if j.cell==9})
    if not keys or len([j for j in jobs if j.cell==9]) < len(keys)*2:
        yield {}
        return
    # Leave memory for CUDA, Windows, worker code and the grading panels.
    free = psutil.virtual_memory().available
    room = min(4<<30,max(0,free-(5<<30))//2)
    row = len(triangle(6)[0])*16
    count = min(room//(row*len(keys)),limit or
                {"tune":49152,"eval":32768,"fork":13568}[jobs[0].stage])
    if count < 512:
        yield {}
        return
    try:
        mem = SharedMemory(create=True,size=row*count*len(keys))
    except (MemoryError,OSError):
        yield {}
        return
    try:
        handles = {k:(mem.name,i*count*row,count) for i,k in enumerate(keys)}
        work = [(k,handle,r,min(256,count-r)) for k,handle in handles.items()
                for r in range(0,count,256)]
        with progress("6q cache",len(keys)*count) as bar:
            for done in consume(pool.imap_unordered(fill,work),bar):
                bar.advance(amount=done)
        yield handles
    finally:
        mem.close()
        mem.unlink()
