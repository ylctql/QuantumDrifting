"""Replayable pure-state benchmark sources, public starts and evaluation-only diagnostics."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import eye, kron, vstack
from scipy.stats import wasserstein_distance

from benchmark_collisions import initial_bases

ROOT = Path(__file__).resolve().parents[1]
BANK = "runs/NATIVE-007/sources/xxz4.npy"
BANK_SHA = "38e0cfcd40fa7fd3c6b6f72baa7554278e853a7d2b6920f1c67fd054b10ede5d"
TASKS = ("mpe6", "ring2", "xxz4")
VARIANTS = ("reference", "shift")
STARTS = ("structured", "haar")
PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])


def cluster_centers(d):
    nodes = np.zeros((3, d), complex)
    nodes[0, 0] = nodes[1, -1] = 1
    nodes[2] = (nodes[0] + nodes[1])/np.sqrt(2)
    return nodes


def rotations(states, axes, angles):
    states = states.copy()
    for site in range(axes.shape[1]):
        spin = np.moveaxis(states.reshape((len(states),) + (2,)*axes.shape[1]), site+1, 1)
        a = angles[:, site, None, None]/2
        v = spin.reshape(len(states), 2, -1)
        out = np.cos(a)*v - 1j*np.sin(a)*(PAULI[axes[:, site]] @ v)
        states = np.moveaxis(out.reshape(spin.shape), 1, site+1).reshape(states.shape)
    return states


def phase_states(phi):
    v = np.zeros((len(phi), 4), complex)
    v[:, 0] = 1/np.sqrt(2)
    v[:, -1] = np.exp(1j*phi)/np.sqrt(2)
    return v


def bond_operators():
    result = []
    for spin in PAULI:
        total = np.zeros((16,16), complex)
        for i in range(4):
            mat = np.ones((1,1))
            for j in range(4):
                mat = np.kron(mat, spin if j in (i, (i+1)%4) else np.eye(2))
            total += mat
        result.append(total)
    return result


@lru_cache(None)
def xxz_bank():
    path = ROOT/BANK
    if sha256(path.read_bytes()).hexdigest() != BANK_SHA:
        raise ValueError("TFQ state bank hash mismatch")
    states = np.load(path, allow_pickle=False)
    xx, yy, zz = bond_operators()
    h = xx+yy+(np.arange(30,181,2)/100)[:,None,None]*zz
    energy = np.linalg.eigvalsh(h)[:,0]
    np.testing.assert_allclose(np.linalg.norm(states,axis=1), 1, atol=1e-9)
    np.testing.assert_allclose((h @ states[:,:,None])[:,:,0], energy[:,None]*states, atol=1e-8)
    return states, zz/4


def source(task, variant, stage, rng):
    shift = variant == "shift"
    if task == "mpe6":
        small = rng.uniform(.04,.15)
        first = (1-small)*rng.uniform(.3,.7)
        weights = np.array([first, 1-small-first, small]) if shift else np.array([.4,.4,.2])
        sigma = rng.uniform(.10,.22) if shift else .05
        axes = rng.integers(3, size=(3,6))
        offsets = rng.normal(0,.22, size=(3,6)) if shift else np.zeros((3,6))
        centers = rotations(cluster_centers(64), axes, offsets)
        def draw(r, n, hold):
            if shift:
                labels = r.choice(3, n, p=weights)
            else:
                # The authors' generator fixes exact counts for each batch.
                a = int(.4*n)
                labels = r.permutation(np.repeat([0,1,2], [a,a,n-2*a]))
            return rotations(centers[labels], r.integers(3,size=(n,6)), r.normal(0,sigma,(n,6)))
        return draw, {"weights":weights.tolist(), "sigma":sigma}, centers
    if task == "ring2":
        kappa = rng.uniform(1.2,3) if shift else 0.
        phase = rng.uniform(-np.pi,np.pi) if shift else 0.
        def draw(r,n,hold):
            return phase_states(r.vonmises(phase,kappa,n))
        return draw, {"kappa":kappa, "phase":phase}, None
    bank, zz = xxz_bank()
    mass = float(rng.choice([rng.uniform(.1,.3),rng.uniform(.7,.9)])) if shift else None
    def draw(r,n,hold):
        # Keep entire consecutive parameter blocks apart, also across stages.
        group = 2*int(stage == "confirm") + int(hold)
        ids = np.flatnonzero(np.arange(76)//4 % 4 == group)
        p = None
        if shift:
            low = ids <= 35  # Delta <= 1
            p = np.where(low, mass/low.sum(), (1-mass)/(~low).sum())
        return bank[r.choice(ids,n,p=p)]
    return draw, {"low_delta_mass":mass}, zz


def initial(task, kind, k, d, rng):
    bases = initial_bases(rng,k,d)
    if kind == "haar":
        return bases
    if task == "mpe6":
        prototypes = cluster_centers(d)[np.arange(k)%3]
    elif task == "ring2":
        prototypes = phase_states(2*np.pi*np.arange(k)/k)
    else:
        singlet = np.array([0,1,-1,0])/np.sqrt(2)
        a = np.kron(singlet,singlet)
        b = a.reshape(2,2,2,2).transpose(3,0,1,2).ravel()
        prototypes = np.array([a,b,(a-b)/np.linalg.norm(a-b)])[np.arange(k)%3]
    noise = bases[:,:,0].copy()
    noise -= (prototypes.conj()*noise).sum(1)[:,None]*prototypes
    seeds = np.cos(.20)*prototypes + np.sin(.20)*noise/np.linalg.norm(noise,axis=1)[:,None]
    bases[:,:,0] = seeds
    return np.linalg.qr(bases)[0]


@lru_cache(None)
def transport_constraints(k,n):
    return vstack([kron(eye(k),np.ones((1,n))), kron(np.ones((1,k)),eye(n))],format="csr")


def ot(states, q, ref):
    costs = np.clip(1-abs(states.conj() @ ref.T)**2,0,1)
    n = len(ref)
    fit = linprog(costs.ravel(), A_eq=transport_constraints(len(q),n),
                  b_eq=np.r_[q,np.ones(n)/n], bounds=(0,None), method="highs")
    if not fit.success:
        raise ValueError(f"Weighted transport failed: {fit.message}")
    return float(fit.fun)


def score(task, states, q, ref, aux):
    out = {"ot":ot(states,q,ref)}
    if task == "mpe6":
        def cluster_stats(x,p):
            f = abs(x.conj() @ aux.T)**2
            near = np.isclose(f,f.max(1,keepdims=True),atol=1e-12,rtol=0)
            return p @ (near/near.sum(1,keepdims=True)), float(p @ (1-f.max(1)))
        found, width = cluster_stats(states,q)
        expected, ref_width = cluster_stats(ref,np.ones(len(ref))/len(ref))
        out.update(cluster_tv=float(abs(found-expected).sum()/2), worst_center=float(1-
                   (abs(states.conj() @ aux.T)**2).max(0).min()), spread_error=abs(width-ref_width))
    elif task == "ring2":
        coherence = 2*states[:,0].conj()*states[:,-1]
        ref_phase = 2*ref[:,0].conj()*ref[:,-1]
        visible = (q>=.01) & (abs(coherence)>=.25)
        angles = np.sort(np.angle(coherence[visible]))
        gap = np.diff(np.r_[angles,angles[:1]+2*np.pi]).max()/(2*np.pi) if len(angles) else 1.
        out.update(leakage=float(np.clip(1-q @ (abs(states[:,[0,-1]])**2).sum(1),0,1)),
                   max_gap=float(gap), phase_error=float(max(abs(q @ coherence**j -
                   np.mean(ref_phase**j)) for j in (1,2,4))))
    else:
        def expectation(z):
            return ((z @ aux.T)*z.conj()).sum(1).real
        out["zz_w1"] = float(wasserstein_distance(expectation(states),expectation(ref),u_weights=q))
    return out
