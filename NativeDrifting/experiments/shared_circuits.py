"""Replayable unitary event sources and parameter-matched students for NATIVE-014."""
from functools import lru_cache
from itertools import product

import numpy as np

from distill_circuits import I, X, Y, Z, teachers, tensor


CELLS = (("bank", 2), ("bank", 3), ("pauli", 2), ("pauli", 4), ("phase", 1),
         ("control", 2), ("control", 4), ("mixed", 2), ("exchange", 4), ("exchange", 6))


def rng_for(*indices):
    return np.random.default_rng(np.random.SeedSequence(indices))


@lru_cache(None)
def spins(n):
    bits = np.arange(2**n)[:, None] >> np.arange(n-1, -1, -1)
    return 1 - 2 * (bits & 1)


def layer(angles, n):
    """RX then RZ on every site followed by the diagonal RZZ layer."""
    count = len(angles)
    factors = np.ones((count, 1, 1), complex)
    for x in angles[:, :n].T:
        c, s = np.cos(x/2), -1j*np.sin(x/2)
        rotation = np.stack((c, s, s, c), axis=1).reshape(count, 2, 2)
        factors = (factors[:, :, None, :, None] * rotation[:, None, :, None, :]).reshape(count, 2*factors.shape[1], -1)
    states = spins(n)
    phases = angles[:, n:2*n] @ states.T + angles[:, 2*n:] @ (states[:, :-1]*states[:, 1:]).T
    return np.exp(-.5j*phases)[:, :, None] * factors


def circuits(angles, n):
    a, b = np.split(angles, 2, axis=1)
    return layer(b, n) @ layer(a, n)


def features(z, k):
    x, y, w = (np.sqrt(2)*np.cos(np.pi*z)).T
    one = np.ones(len(z))
    if k == 4:
        return np.column_stack((one, x, y, w))/2
    xterms = [one, x]
    if k == 16:
        xterms.extend(np.sqrt(2)*np.cos(j*np.pi*z[:, 0]) for j in (2, 3))
    return np.column_stack([a*b*c for a, b, c in product(xterms, (one, y), (one, w))])/np.sqrt(k)


@lru_cache(None)
def grid(k):
    if k == 4:
        pts = [[.25, .25, .25], [.25, .75, .75], [.75, .25, .75], [.75, .75, .25]]
    else:
        pts = list(product((np.arange(k//4)+.5)/(k//4), [.25, .75], [.25, .75]))
    return features(np.array(pts), k)


class Student:
    def __init__(self, architecture, start, n):
        self.arch, self.n, self.k = architecture, n, len(start)
        self.weights = start.copy() if architecture == "branch" else grid(self.k).T @ start

    def design(self, rng, size):
        if self.arch == "shared":
            return features(rng.random((size, 3)), self.k)
        basis = np.eye(self.k) if self.arch == "branch" else grid(self.k)
        return basis[rng.integers(self.k, size=size)]

    def draw(self, rng, size):
        if self.arch == "branch":
            return circuits(self.weights, self.n)[rng.integers(self.k, size=size)]
        return circuits(self.design(rng, size) @ self.weights, self.n)


def haar_site(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    return q[0]*I + 1j*(q[1]*X + q[2]*Y + q[3]*Z)


class Teacher:
    def __init__(self, cell, rng):
        f, n = CELLS[cell]
        self.family, self.n, self.d = f, n, 2**n
        self.bank = None
        if f == "bank":
            self.bank = teachers(n, 4, 8, rng)[0]
            self.mass = np.ones(4)/4
        elif f == "pauli":
            v = tensor([haar_site(rng) for _ in range(n)])
            self.bank = np.stack([v @ tensor([p]*n) @ v.conj().T for p in (I, X, Y, Z)])
            self.mass = rng.permutation([.5, .25, .125, .125])
        elif f == "phase":
            self.center, self.width = rng.uniform(-.3, .3), rng.uniform(.6, 1)
        elif f == "control":
            self.bias = rng.uniform(-.6, .6, 3*n-1)
            self.signs = rng.choice([-1, 1], (3, 3*n-1))
        elif f == "mixed":
            self.p, self.width = rng.uniform(.2, .8), rng.uniform(np.pi/6, np.pi/3)
            self.axes = np.stack([tensor([X, X]), tensor([Z, Z])])
        elif f == "exchange":
            self.width, self.duration = rng.uniform(.5, 2), rng.uniform(.3, .8)
            z = spins(n)
            h = np.diag((z[:, :-1]*z[:, 1:]).sum(axis=1)/4)
            for j in range(n-1):
                row = np.flatnonzero(z[:, j] != z[:, j+1])
                h[row, row ^ (3 << (n-j-2))] += .5
            self.blocks = [(idx, h[np.ix_(idx, idx)]) for sector in range(n+1)
                           if len(idx := np.flatnonzero((z < 0).sum(axis=1) == sector))]

    def draw(self, rng, size):
        f, n = self.family, self.n
        if self.bank is not None:
            return self.bank[rng.choice(len(self.bank), size=size, p=self.mass)]
        if f == "phase":
            a = self.center + self.width*rng.uniform(-1, 1, size)
            return np.eye(2)[None]*np.exp(-.5j*a[:, None]*spins(1).T)[:, None, :]
        if f == "control":
            u, v = rng.uniform(-1, 1, (size, 2)).T
            angles = self.bias + np.column_stack((.6*u, .5*v, .25*u*v)) @ self.signs
            step = layer(angles/8, n)
            return np.linalg.matrix_power(step, 8)
        if f == "mixed":
            a = rng.uniform(-self.width, self.width, size)[:, None, None]
            axis = self.axes[(rng.random(size) >= self.p).astype(int)]
            return np.cos(a)*np.eye(4) - 1j*np.sin(a)*axis
        diag = rng.uniform(-self.width, self.width, (size, n)) @ spins(n).T / 2
        out = np.zeros((size, self.d, self.d), complex)
        for idx, core in self.blocks:
            matrix = core + diag[:, idx, None]*np.eye(len(idx))
            vals, vecs = np.linalg.eigh(matrix)
            out[:, idx[:, None], idx] = (vecs*np.exp(-1j*self.duration*vals)[:, None, :]) @ vecs.transpose(0, 2, 1)
        return out
