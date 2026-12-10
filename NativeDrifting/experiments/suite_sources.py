"""Replayable targets and held-out diagnostics for the external ensemble suite."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import wasserstein_distance

from benchmark_collisions import BENCH
from bench_data import haar, target

DATA = BENCH.parents[2]/"runs/NATIVE-005/sources"
TASKS = ("circle","noise","ntangled","vqe","six22","six45")
DIM = dict(zip(TASKS,(2,4,8,16,2,2)))


@lru_cache
def nt_unitary(level):
    weights = np.load(DATA/f"hwe_3q_ps_{level}_3_weights.npy", allow_pickle=False)
    u = np.eye(8, dtype=complex)
    for layer in weights:
        local = np.ones((1,1),complex)
        for theta,phi,lam in layer:
            c,s = np.cos(theta/2),np.sin(theta/2)
            gate = np.array([[c,-np.exp(1j*lam)*s],
                             [np.exp(1j*phi)*s,np.exp(1j*(phi+lam))*c]])
            local = np.kron(local, gate)
        for mask in (6,3):
            u = local@u
            u[(np.arange(8)&mask)==mask] *= -1
    np.testing.assert_allclose(u.conj().T@u, np.eye(8), atol=1e-12)
    return u


def nt_events(rng, n, levels=None):
    a,b,c = (haar(rng,n,2) for _ in range(3))
    product = np.einsum("ni,nj,nk->nijk",a,b,c).reshape(n,8)
    levels = rng.choice([5,25],n) if levels is None else np.full(n, levels)
    out = np.empty_like(product)
    for level in (5,25):
        mask = levels == level
        out[mask] = product[mask] @ nt_unitary(level).T
    return out


def ce(states):
    # For a pure three-qubit state each two-qubit purity equals the
    # complementary one-qubit purity. Include the empty and full subsets.
    tensor = states.reshape(-1,2,2,2)
    purities = np.zeros(len(states))
    for i in (1,2,3):
        a = np.moveaxis(tensor,i,1).reshape(-1,2,4)
        rho = a @ a.conj().swapaxes(1,2)
        purities += np.sum(abs(rho)**2,axis=(1,2))
    return (3-purities)/4


@lru_cache
def vqe_bank():
    with np.load(DATA/"vqe4.npz",allow_pickle=False) as bank:
        return bank["states"],bank["split"]


@lru_cache
def energy_probes():
    # Common open chain TFIM and Heisenberg probes, with the coefficients
    # of the first two Hamiltonians in the data provider's README.
    x = np.array([[0,1],[1,0]])
    y = np.array([[0,-1j],[1j,0]])
    z = np.diag([1,-1])
    def op(pauli, sites):
        mat = np.ones((1,1))
        for i in range(4):
            mat = np.kron(mat, pauli if i in sites else np.eye(2))
        return mat
    tfim = sum(op(z,(i,i+1)) for i in range(3)) + 2*sum(op(x,(i,)) for i in range(4))
    heis = sum(op(p,(i,i+1)) for p in (x,y,z) for i in range(3)) + 2*sum(op(z,(i,)) for i in range(4))
    return tfim, heis


def octahedron(degrees=0):
    phase = np.exp(1j*np.deg2rad(degrees))
    return np.array([[1,phase],[1,-phase],[1,1j*phase],[1,-1j*phase],
                     [np.sqrt(2),0],[0,np.sqrt(2)]],dtype=complex)/np.sqrt(2)


def draw(task, rng, n, stage, holdout):
    if task in ("circle","noise"):
        return target(task,rng,n)
    if task == "ntangled":
        return nt_events(rng,n)
    if task == "vqe":
        states, split = vqe_bank()
        choices = np.flatnonzero(split == (2*int(stage=="confirm")+int(holdout)))
        return states[rng.choice(choices, size=n, replace=n>len(choices) or holdout)]
    raise ValueError(task)


def bloch(states):
    c = states[:,0].conj()*states[:,1]
    return np.column_stack((2*c.real,2*c.imag,abs(states[:,0])**2-abs(states[:,1])**2))


def matching(x,y):
    cost = np.clip(1-abs(x.conj()@y.T)**2,0,1)
    a,b = linear_sum_assignment(cost)
    return float(cost[a,b].mean())


def diagnostics(task,x,y):
    if task == "ntangled":
        a,b = ce(x),ce(y)
        return {"ce_w1":wasserstein_distance(a,b), "ce_mean":a.mean(),
                "target_ce_mean":b.mean(), "low_ce_mass_error":abs((a<.15).mean()-(b<.15).mean())}
    if task == "vqe":
        result = {}
        for name,h in zip(("tfim","heisenberg"), energy_probes()):
            def energy(v):
                return np.sum(v.conj()*(v@h.T),axis=1).real/4
            result[name+"_energy_w1_per_site"] = wasserstein_distance(energy(x),energy(y))
        return result
    if task.startswith("six"):
        moment = float((bloch(x)**4).sum(axis=1).mean())
        return {"fourth_moment":moment,"fourth_error":abs(1-moment)}
    raise ValueError(task)
