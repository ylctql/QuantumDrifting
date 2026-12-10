"""Paired finite-record training on two pinned, correlated Ising branches."""
import math
from functools import lru_cache

import numpy as np
import torch
from scipy.linalg import eigh

from data import chain
from models import attraction_loss, unit


PARTICLES, RECORDS, COPIES, STEPS = 16, 256, 4096, 128
MOVING = ("drift", "drift_mag", "mmd", "mmd_mag")
RATES = (.04, .16)
TEMPS = (.02, .05, .2)
CHECKS = (0, 32, 64, STEPS)


@lru_cache(None)
def source(n, h):
    base, transverse, indices = chain(n, "ising")
    down = np.array([int(i).bit_count() for i in indices])
    magnetization = 1 - 2 * down / n
    edge = 2. - 2*((indices & 1) + (indices >> (n-1)))
    ham = base + h*transverse - .45*np.diag(edge)
    energy, vec = eigh(ham, subset_by_index=(0, 0), check_finite=False)
    plus = np.abs(vec[:, 0])
    minus = plus[::-1].copy()
    assert np.linalg.norm(ham @ plus - energy[0]*plus) < 1e-9
    assert np.linalg.norm((ham + .9*np.diag(edge)) @ minus - energy[0]*minus) < 1e-9
    schmidt = np.linalg.svd(plus.reshape(2**(n//2), -1), compute_uv=False)**2
    schmidt = schmidt[schmidt > 1e-15]
    info = dict(entropy_bits=float(-schmidt @ np.log2(schmidt)),
                fidelity=float((plus @ minus)**2), plus_m=float(plus**2 @ magnetization))
    assert info["entropy_bits"] > 1e-6 and info["plus_m"] > .25
    return np.stack([plus, minus]), down, magnetization, info


def measurements(states, p, rng):
    # A group replays the same state. Drop its hidden source label before training.
    choices = rng.random(RECORDS) >= p
    return np.stack([rng.multinomial(COPIES, states[int(i)]**2) for i in choices])


def prepare(n, h, seed, p, validation=False):
    states, down, mag, info = source(n, h)
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)]
    counts = measurements(states, p, streams[0])
    train = np.sqrt(counts / COPIES)
    signs = counts @ mag > 0
    # The same two empirical starting peaks are supplied to every arm.
    centers = np.stack([np.sqrt(group.sum(0)/group.sum()) for group in
                        (counts[signs], counts[~signs])])
    start = np.repeat(centers, PARTICLES//2, axis=0)
    noise = streams[1].normal(size=start.shape)
    noise -= (noise*start).sum(1, keepdims=True)*start
    noise /= np.linalg.norm(noise, axis=1, keepdims=True)
    start = start*math.cos(.045) + noise*math.sin(.045)
    batches = streams[2].integers(0, len(train), size=(STEPS, PARTICLES))
    observed = np.sqrt(measurements(states, p, streams[3])/COPIES) if validation else None
    return (torch.from_numpy(train), torch.from_numpy(start), batches,
            torch.from_numpy(mag)), (down, states, np.array([p, 1-p]), info, observed)


def kernel(a, b, mag, with_mag, scale=None):
    # Euclidean distance of projector (+ optional magnetization feature), as in attraction_loss.
    d2 = 2*(1 - (a @ b.T).square())
    if with_mag:
        d2 = d2 + .15*((a.square() @ mag)[:, None] - b.square() @ mag).square()
    # Zero subgradient at coincident rays. No sqrt(0) in the differentiated branch.
    dist = torch.where(d2 > 1e-14, d2.clamp_min(1e-14).sqrt(), 0.)
    if scale is None:
        return dist
    return sum(torch.exp(-dist/(scale*t)) for t in TEMPS)/len(TEMPS)


def mmd_loss(x, y, mag, with_mag):
    with torch.no_grad():
        scale = kernel(x, torch.cat([y, x]), mag, with_mag).mean().clamp_min(1e-6)
    return kernel(x, x, mag, with_mag, scale).mean() - 2*kernel(x, y, mag, with_mag, scale).mean()


def train_motion(data, method, rate, tick):
    train, start, batches, mag = data
    with_mag = method.endswith("_mag")
    ops = torch.diag(mag if with_mag else torch.zeros_like(mag)).unsqueeze(0)
    # Linear decoder: a separate residual per label plus a shared displacement.
    # Each of the 16 outputs can represent either branch.
    residual = torch.nn.Parameter(torch.zeros_like(start))
    shared = torch.nn.Parameter(torch.zeros_like(start[0]))
    optimizer = torch.optim.Adam([residual, shared], lr=rate/math.sqrt(start.shape[1]))
    snapshots = {0: start.numpy()}
    for step, indices in enumerate(batches, 1):
        x = unit(start + residual + .25*shared)
        y = train[indices]
        if method.startswith("drift"):
            loss = attraction_loss(x, y, ops)
        else:
            loss = mmd_loss(x, y, mag, with_mag)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step in CHECKS:
            snapshots[step] = unit(start + residual + .25*shared).detach().numpy()
        if step % 16 == 0:
            tick(step/STEPS)
    return snapshots


def fitted_weights(data):
    train, start, _, mag = data
    # Average model-model and model-data distances with equal mass on each side.
    scale = .5*(kernel(start, start, mag, False).mean() + kernel(start, train, mag, False).mean())
    kxx = kernel(start, start, mag, False, scale)
    kxy = kernel(start, train, mag, False, scale).mean(1)
    w0 = torch.zeros(PARTICLES, dtype=start.dtype)
    w0[PARTICLES//2:] = 2/PARTICLES
    delta = w0.flip((0,)) - w0
    q = float(((delta @ (kxy-kxx@w0))/(delta @ kxx @ delta)).clamp(0, 1))
    return (w0 + q*delta).numpy(), q


def distribution(states, weights, down, n):
    probs = states**2
    mags = 1 - 2*np.arange(n+1)/n
    hist = np.bincount(down, weights=weights @ probs, minlength=n+1)
    centers = probs @ mags[down]
    groups = np.where(centers > .25, 2, np.where(centers < -.25, 0, 1))
    split = np.bincount(groups, weights=weights, minlength=3)
    return hist, split


def score(x, w, target, down, n):
    hist, split = distribution(x, w, down, n)
    truth, true_split = target
    mags = 1 - 2*np.arange(n+1)/n
    masks = [mags < -.25, np.abs(mags) <= .25, mags > .25]
    peaks = np.array([hist[m].sum() for m in masks])
    true_peaks = np.array([truth[m].sum() for m in masks])
    def shape_tv(mask):
        a, b = hist[mask], truth[mask]
        if min(a.sum(), b.sum()) <= 1e-14:
            return 1.
        return .5*np.abs(a/a.sum()-b/b.sum()).sum()
    shapes = [shape_tv(masks[0]), shape_tv(masks[2])]
    errors = np.array([.5*np.abs(split-true_split).sum(), .5*np.abs(peaks-true_peaks).sum(),
                       np.mean(shapes), abs(peaks[1]-true_peaks[1])])
    ratios = errors / [1/16, 1/16, .05, .03]
    return dict(zip(("branch_tv", "peak_mass_tv", "shape_tv", "middle_error"), errors),
                passed=bool(np.max(ratios) <= 1+1e-10), severity=float(np.max(ratios)),
                measured_peaks=peaks.tolist(), branch_mass=split.tolist(),
                shape_by_peak=shapes, hist=hist.tolist())
