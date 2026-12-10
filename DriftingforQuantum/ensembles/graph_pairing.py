"""Noiseless 5-qubit graph-state controls, with exact target probabilities."""
import math
from collections import Counter
import time

import numpy as np
import torch

from guarded_ar import EPSILON, TEMPERATURES, discrepancy, rms
from models import exp_map, horizontal, inner, overlap, product
from scale_study import attraction, moments, pauli_actions
from trajectory_graph_data import graph_basis


CASES = {"base": (32, .25), "small": (16, .25), "large": (64, .25),
         "skew50": (32, .5), "skew75": (32, .75)}
ARMS = ("ar", "guard_balanced", "guard_iid", "first_balanced", "first_iid", "first_noise", "guard_noise")
ANGLE_STEP, STEPS = .12, 160


def inputs(case, seed):
    n, heavy_mass = CASES[case]
    rng = np.random.default_rng(seed + 55000)
    heavy = rng.permutation(32)[:8]
    p = np.full(32, (1-heavy_mass)/24)
    p[heavy] = heavy_mass/8
    eye = torch.eye(32, dtype=torch.complex128)
    init = eye[rng.choice(32, n, replace=False)] if n < 32 else eye.repeat(n//32, 1)
    return init, torch.as_tensor(graph_basis()), torch.from_numpy(p)


def tv_floor(p, n):
    # Largest remainder minimizes total variation for n equal-weight atoms.
    desired = n*p
    counts = np.floor(desired)
    order = np.argsort(-(desired-counts))
    counts[order[:n-int(counts.sum())]] += 1
    return float(np.abs(counts/n-p).sum()/2)


def mode_scores(x, target, p):
    prob = overlap(x, target)
    best, labels = prob.max(1)
    found = torch.bincount(labels[best >= .8], minlength=len(p))
    mass = found.double()/len(x)
    return dict(modes=int((found > 0).sum()), tv=float(1-torch.minimum(mass,p).sum()),
                accepted=int(found.sum()), best_fidelity=float(best.mean()),
                recovered_ids=torch.where(found > 0)[0].tolist(), mode_counts=found.tolist())


def weighted_geometry(x, target, p, actions, need_floor=True):
    # Quadrature version of Algorithm 2: each side carries mass 1/2 even when N != 32.
    # n*p is the multiplicity of each positive anchor; negative multiplicities are 1.
    anchors = torch.cat([target, x.detach()])
    obs = moments(anchors, actions)
    gram = overlap(anchors,anchors) + .15*product(obs,obs)
    diag = gram.diagonal()
    squared = diag[:,None]+diag[None,:]-2*gram
    n, m = len(x), len(target)
    mult = torch.cat([n*p, torch.ones(n, dtype=p.dtype)])
    distance = squared[m:].clamp_min(0).sqrt()
    idx = torch.arange(n)
    distance[idx, m+idx] = 0
    scale = ((distance*mult).sum()/(2*n*n)).clamp_min(1e-6)
    weights = torch.zeros_like(distance)
    for temp in TEMPERATURES:
        logits = -distance/(temp*scale)
        logits[idx, m+idx] = -torch.inf
        a = (logits.softmax(0)*(logits+mult.log()).softmax(1)*mult).sqrt()
        pos, neg = a[:, :m], a[:, m:]
        c = torch.cat([pos*neg.sum(1,keepdim=True), -neg*pos.sum(1,keepdim=True)],1)
        norm = ((c@gram*c).sum(1).mean().clamp_min(1e-16)).sqrt()
        weights += c/(len(TEMPERATURES)*norm*scale)
    cross = overlap(x,anchors) + .15*product(moments(x,actions),obs)
    loss = -(cross*weights).sum(1).mean()
    if not need_floor:
        return loss, 0.
    # Full finite-law MMD (with diagonals), evaluated on the same frozen Gram.
    dist = torch.where(squared > 1e-13, squared, 0.).sqrt()
    kernel = sum(torch.exp(-dist/(math.sqrt(2)*t)) for t in TEMPERATURES)/len(TEMPERATURES)
    signed = torch.cat([p, -torch.ones(n, dtype=p.dtype)/n])
    d2 = float(signed @ kernel @ signed)
    return loss, math.sqrt(d2) if d2 > 1e-14 else 0.


def raw_field(x, target, p, actions, original, need_floor):
    if original:
        loss = attraction(x, target, actions, TEMPERATURES)
        d = discrepancy(x, target, actions, exact=True)[1] if need_floor else 0.
    else:
        loss, d = weighted_geometry(x, target, p, actions, need_floor)
    grad, = torch.autograd.grad(loss, x)
    return horizontal(x.detach(), -len(x)*grad), EPSILON*d


def assign(n, p, policy, rng):
    if policy == "iid":
        return torch.multinomial(p, n, replacement=True, generator=rng)
    if bool((p == p[0]).all()):
        # Exact previous pairing at n=32, balanced subsets/cycles otherwise.
        return torch.cat([torch.randperm(len(p), generator=rng) for _ in range(math.ceil(n/len(p)))])[:n]
    # Randomized systematic allocation: each count is floor(n*p) or ceil(n*p),
    # with expectation n*p. Shuffle both ordering of modes and assigned particles.
    order = torch.randperm(len(p), generator=rng)
    offset = torch.rand((), dtype=p.dtype, generator=rng)
    grid = (torch.arange(n, dtype=p.dtype)+offset)/n
    slots = torch.searchsorted(p[order].cumsum(0), grid).clamp_max(len(p)-1)
    return order[slots][torch.randperm(n, generator=rng)]


@torch.no_grad()
def kick(x, target, p, policy, rng):
    if policy == "noise":
        z = torch.randn(x.shape, dtype=x.dtype, generator=rng)
        direction = horizontal(x, z)
        return direction/rms(direction), []
    # A complete draw with no nonzero tangent is possible at later atomic states.
    # Resample the assignment only in this degenerate event.
    for _ in range(100):
        ids = assign(len(x), p, policy, rng)
        y = target[ids]
        z = inner(x, y)
        tol = 32*torch.finfo(x.real.dtype).eps
        angle = torch.rand(z.shape, dtype=x.real.dtype, generator=rng)*(2*math.pi)
        phase = torch.where(z.abs() > tol, z.conj()/z.abs().clamp_min(tol), torch.polar(torch.ones_like(angle),angle))
        tangent = horizontal(x, phase*y)
        length = tangent.norm(dim=-1, keepdim=True)
        direction = tangent*(torch.atan2(length,z.abs())/length.clamp_min(tol))
        norm = rms(direction)
        if norm > tol:
            return direction/norm, ids.tolist()
    raise ArithmeticError("Could not obtain a nonzero direction from the target law")


def fit(case, arm, seed, steps=STEPS):
    x, target, p = inputs(case, seed)
    actions = pauli_actions(5)
    rng = torch.Generator().manual_seed(seed + 210000)
    counts, curve = Counter(), []
    first_ids = []
    elapsed = 0.
    for step in range(1, steps+1):
        started = time.perf_counter()
        forced = step == 1 and arm.startswith("first_")
        guarded = arm.startswith("guard_")
        raw, floor = raw_field(x.detach().requires_grad_(), target, p, actions, case == "base",
                               guarded or forced or step == 1)
        a = rms(raw)
        action, field = "keep", raw
        tol = 32*torch.finfo(x.real.dtype).eps
        stalled = a <= tol and a < floor
        if forced or (guarded and stalled):
            policy = arm.split("_",1)[1]
            direction, ids = kick(x, target, p, policy, rng)
            if policy == "noise" and forced:
                field = raw + floor*direction
                # Match the total RMS of the first directed control even off the exact stall.
                field = field*(floor/rms(field)) if rms(field) else field
            else:
                field = floor*direction
            action = "forced" if forced else "rescue"
            if step == 1:
                first_ids = ids
        elif guarded and a < floor:
            field = (floor/a)*raw
            action = "scale"
        counts[action] += 1
        if step == 1:
            first = dict(raw_rms=a, floor=floor, applied_rms=rms(field), action=action, ids=first_ids)
        with torch.no_grad():
            x = exp_map(x, ANGLE_STEP*field)
        elapsed += time.perf_counter()-started
        if step in (1,8,16,32,64,96,128,160) or step == steps:
            curve.append(dict(step=step, **mode_scores(x,target,p)))
    return dict(first=first, counts=dict(counts), curve=curve, seconds=elapsed)
