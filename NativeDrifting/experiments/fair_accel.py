"""NATIVE-024 simulator kernels. Keep every measurement in the original RNG order."""
import math
import numpy as np
from numba import njit

from budget_path import Meter, Shared
from scale_chain import paired
from shared_training import BudgetEnd


@njit(cache=True)
def matrices(theta, n):
    """RX is a tensor product. Form R1 by xor and apply R2 with pairs of rows."""
    d = 1 << n
    h = 3*n-1
    out = np.empty((len(theta), d, d), np.complex128)
    row = np.empty(d, np.complex128)
    for batch in range(len(theta)):
        a = theta[batch]
        v = out[batch]
        row[0] = 1.
        for site in range(n):
            half = .5*a[n-1-site]
            c, s = math.cos(half), -1j*math.sin(half)
            offset = 1 << site
            for i in range(offset):
                row[i+offset] = s*row[i]
                row[i] *= c
        for layer in range(2):
            if layer:
                for site in range(n):
                    half = .5*a[h+n-1-site]
                    c, s = math.cos(half), -1j*math.sin(half)
                    offset = 1 << site
                    for i in range(d):
                        if i & offset:
                            continue
                        for col in range(d):
                            x, y = v[i,col], v[i+offset,col]
                            v[i,col], v[i+offset,col] = c*x+s*y, s*x+c*y
            for i in range(d):
                prev = 0
                angle = 0.
                for site in range(n):
                    z = 1-2*((i >> (n-1-site)) & 1)
                    angle += z*a[layer*h+n+site]
                    if site:
                        angle += z*prev*a[layer*h+2*n+site-1]
                    prev = z
                phase = complex(math.cos(.5*angle), -math.sin(.5*angle))
                for col in range(d):
                    v[i,col] = phase*(v[i,col] if layer else row[i ^ col])
    return out


@njit(cache=True)
def probabilities(q, source, ix, table, d):
    """Contract only the requested pairs, without allocating repeated matrices."""
    p = np.empty(len(ix), np.float64)
    for i in range(len(ix)):
        u, v = q[i//len(source) if table else i], source[ix[i]]
        z = 0j
        for j in range(len(u)):
            z += u[j].conjugate()*v[j]
        p[i] = min(1., (z.real*z.real+z.imag*z.imag)/(d*d))
    return p


class FastStudent(Shared):
    def draw(self, rng, size):
        return matrices(self.design(rng, size) @ self.weights, self.n)


class FastMeter(Meter):
    """The 6q frozen-student side can use an 8-state exact spatial contraction."""
    def __init__(self, teacher, student, seed, limit, chain):
        super().__init__(teacher, student, seed, limit)
        self.chain = chain

    def draw(self, side, count):
        if self.chain and side:
            self.opened[1] += count
            a = self._student.design(self._streams[1], count) @ self._student.weights
            return a, np.zeros(count, int)
        return super().draw(side,count)

    def read(self, side, events, indices, queries, shots, local, *, table=False):
        if local:
            return super().read(side, events, indices, queries, shots, local, table=table)
        source, used = events
        count = shots*len(indices) if isinstance(shots,int) else int(shots.sum())
        room = self.limit-sum(self.reads)
        if room < count:
            # Delegate partial-batch accounting to the original meter. It raises
            # before any probability or random bit of the partial call is used.
            return super().read(side, events, indices, queries, shots, local, table=table)
        self.reads[side] += count
        if not side:
            np.add.at(used,indices,shots)
            self.peak = max(self.peak,int(used.max(initial=0)))
            if self.peak > 128:
                raise ValueError("Replay allowance exceeded")
        n = self._student.n
        if side and self.chain:
            q = np.repeat(queries,len(source),axis=0) if table else queries
            p = paired(q, source[indices], n)
        else:
            p = probabilities(queries.reshape(len(queries),-1), source.reshape(len(source),-1),
                              indices, table, 1<<n)
        return self._streams[2].binomial(shots, p)
