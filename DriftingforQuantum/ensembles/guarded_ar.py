"""Direction-preserving step floor for the existing projective attraction field."""
import math

import torch

from models import horizontal, inner, overlap, product
from scale_study import attraction, moments


TEMPERATURES = (.02, .05, .2)
EPSILON = .5


@torch.no_grad()
def discrepancy(x, target, actions, exact):
    # Fixed bandwidths keep the off-diagonal statistic unbiased for iid batches.
    states = torch.cat((x, target)).to(torch.complex128)
    obs = moments(states, actions)
    gram = overlap(states, states) + .15 * product(obs, obs)
    diag = gram.diagonal()
    squared = diag[:, None] + diag[None, :] - 2 * gram
    distance = torch.where(squared > 1e-13, squared, 0.).sqrt()
    kernel = sum(torch.exp(-distance / (math.sqrt(2) * t)) for t in TEMPERATURES) / len(TEMPERATURES)
    n = len(x)

    def within(block):
        if exact:
            return block.mean()
        return (block.sum() - block.trace()) / (len(block) * (len(block) - 1))

    signed = float(within(kernel[:n, :n]) + within(kernel[n:, n:]) - 2 * kernel[:n, n:].mean())
    return signed, math.sqrt(signed) if signed > 1e-14 else 0.


def rms(v):
    return float(v.abs().square().sum(-1).mean().sqrt())


@torch.no_grad()
def rescue(x, target, rng):
    # One target per particle. At the cut locus choose a relative phase uniformly.
    indices = torch.randperm(len(target), generator=rng)
    for _ in range(len(target)):
        y = target[indices]
        z = inner(x, y)
        tol = 32 * torch.finfo(x.real.dtype).eps
        angle = torch.rand(z.shape, generator=rng, dtype=x.real.dtype) * (2 * math.pi)
        phase = torch.where(z.abs() > tol, z.conj() / z.abs().clamp_min(tol), torch.polar(torch.ones_like(angle), angle))
        tangent = horizontal(x, phase * y)
        length = tangent.norm(dim=-1, keepdim=True)
        direction = tangent * (torch.atan2(length, z.abs()) / length.clamp_min(tol))
        magnitude = rms(direction)
        if magnitude > tol:
            return direction / magnitude
        indices = indices.roll(1)
    raise ValueError("A positive empirical discrepancy requires at least one distinct target")


def step_field(x, target, actions, rng, arm, exact=False):
    """Return a training surrogate and the detached physical field for diagnostics."""
    base = attraction(x, target, actions, TEMPERATURES)
    grad, = torch.autograd.grad(base, x, retain_graph=True)
    with torch.no_grad():
        field = horizontal(x, -len(x) * grad)
        a = rms(field)
        signed, d = discrepancy(x, target, actions, exact)
        floor = EPSILON * d
        zero = 32 * torch.finfo(x.real.dtype).eps
    action = "keep"
    if arm != "ar" and a < floor:
        if a > zero:
            factor = floor / a
            base = base * factor
            field = field * factor
            action = "scale"
        elif arm == "guard":
            field = floor * rescue(x.detach(), target, rng)
            # The negative output gradient is exactly the frozen tangent / batch.
            base = -inner(x, field).real.mean()
            action = "rescue"
    return base, field, dict(action=action, ar_rms=a, rms=rms(field), d2=signed, floor=floor)
