"""Measurement bound and matched branch allocation for the ISING-002 screen."""
import math
import numpy as np
from scipy.linalg import eigh
import torch

from data import chain
from ising_phase_training import COPIES, PARTICLES, RECORDS, STEPS, distribution, mmd_loss, score
from models import attraction_loss, unit


def geometry(branches, mag):
    basis, _ = np.linalg.qr(branches.T)
    central = np.abs(mag) <= .25
    restricted = basis[central].T @ basis[central]
    upper = float(np.linalg.eigvalsh(restricted)[-1])
    # Independent computation in the two nonorthogonal source coordinates.
    direct = eigh(branches[:,central] @ branches[:,central].T, branches @ branches.T,
                  eigvals_only=True)[-1]
    if abs(upper-direct) > 1e-10:
        raise ValueError("Inconsistent subspace bound")
    return basis, upper


def make_source(n, h, seed):
    rng = np.random.default_rng(seed)
    bonds = rng.uniform(.9, 1.1, n-1)
    _, transverse, ids = chain(n, "ising")
    z = 1 - 2*((ids[:,None] >> np.arange(n)) & 1)
    zz = z[:,:-1] * z[:,1:]
    edge = z[:,0] + z[:,-1]
    ham = h*transverse - np.diag(zz @ bonds + .45*edge)
    eig, v = eigh(ham, subset_by_index=(0,0), check_finite=False)
    plus = np.abs(v[:,0])
    minus = plus[::-1].copy()
    assert np.linalg.norm(ham @ plus - eig[0]*plus) < 1e-9
    assert np.linalg.norm((ham + np.diag(.9*edge)) @ minus - eig[0]*minus) < 1e-9
    mag = z.mean(1)
    assert plus**2 @ mag > .25
    return np.stack((plus, minus)), mag, (z < 0).sum(1), bonds


def records(branches, mag, p, seed):
    source_rng, noise_rng, batch_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
    if p == .5:
        labels = source_rng.permutation(np.repeat([0,1], RECORDS//2))
    else:
        labels = (source_rng.random(RECORDS) >= p).astype(int)
    counts = np.stack([source_rng.multinomial(COPIES, branches[j]**2) for j in labels])
    signs = counts @ mag > 0
    freq = float(signs.mean())
    k = round(PARTICLES*freq)
    if not 0 < k < PARTICLES:
        raise ValueError("Measured groups cannot represent both branches")
    centers = np.stack([np.sqrt(group.sum(0)/group.sum()) for group in (counts[signs], counts[~signs])])
    noise = noise_rng.normal(size=(PARTICLES, len(mag)))
    templates = []
    for c in centers:
        tangent = noise - (noise@c)[:,None]*c
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        templates.append(c*math.cos(.045) + tangent*math.sin(.045))
    batches = np.concatenate([batch_rng.choice(np.flatnonzero(signs), (STEPS,k)),
                              batch_rng.choice(np.flatnonzero(~signs), (STEPS,PARTICLES-k))], axis=1)
    return torch.from_numpy(np.sqrt(counts/COPIES)), templates, batches, freq, k


def location(x, mag):
    center = x.square() @ mag
    return (center > .25).int() - (center < -.25).int()


def fit(x0, train, batches, mag, method, tick):
    start = torch.from_numpy(x0)
    residual = torch.nn.Parameter(torch.zeros_like(start))
    shared = torch.nn.Parameter(torch.zeros_like(start[0]))
    adam = torch.optim.Adam((residual, shared), lr=.04/math.sqrt(start.shape[1]))
    ops = torch.zeros((1,len(mag),len(mag)), dtype=start.dtype)
    initial = location(start, mag)
    visited_middle = initial==0
    crossed = torch.zeros_like(visited_middle)
    for t, idx in enumerate(batches, 1):
        x = unit(start + residual + .25*shared)
        y = train[idx]
        loss = attraction_loss(x,y,ops) if method=="drift" else mmd_loss(x,y,mag,False)
        adam.zero_grad(set_to_none=True)
        loss.backward()
        adam.step()
        with torch.no_grad():
            now = unit(start + residual + .25*shared)
            pos = location(now, mag)
            visited_middle |= pos==0
            crossed |= pos*initial < 0
        if t%16 == 0:
            tick(t/STEPS)
    return now.numpy(), int(visited_middle.sum()), int(crossed.sum())


def evaluate(x, down, n, target, basis, upper, k):
    weights = np.full(PARTICLES,1/PARTICLES)
    out = score(x, weights, target, down, n)
    quota = np.array([1-k/PARTICLES, 0., k/PARTICLES])
    out.update(witness=out["measured_peaks"][1]-upper,
               leakage=float(1-np.square(x@basis).sum(1).mean()),
               quota_tv=float(np.abs(np.array(out["branch_mass"])-quota).sum()/2))
    return out


def experiment(n, h, seed, majority, tick):
    truth, mag, down, bonds = make_source(n,h,seed)
    basis, upper = geometry(truth,mag)
    out = dict(n=n,h=h,seed=seed,bonds=bonds.tolist(),upper=upper,conditions={})
    for i, (name,p) in enumerate((("skew", majority),("balanced", .5))):
        train, templates, batches, freq, k = records(truth,mag,p,seed*10+i)
        target = distribution(truth,np.array([p,1-p]),down,n)
        rows = {}
        for j,(init,first) in enumerate((("equal",PARTICLES//2),("quota",k))):
            x0 = np.concatenate([templates[0][:first],templates[1][first:]])
            rows[init+"_frozen"] = evaluate(x0,down,n,target,basis,upper,k)
            for l, method in enumerate(("drift","mmd")):
                def notify(fraction):
                    tick(f"{name}/{init}/{method}",(4*i+2*j+l+fraction)/8)
                if j==1 and k==PARTICLES//2:
                    rows[init+"_"+method] = dict(rows["equal_"+method])
                    notify(1.)
                    continue
                x, middle, crossed = fit(x0,train,batches,torch.from_numpy(mag),method,notify)
                result = evaluate(x,down,n,target,basis,upper,k)
                result.update(labels_visited_middle=middle, labels_crossed=crossed)
                rows[init+"_"+method] = result
        out["conditions"][name] = dict(p=p, observed_q=freq, quota=k, rows=rows)
    return out
