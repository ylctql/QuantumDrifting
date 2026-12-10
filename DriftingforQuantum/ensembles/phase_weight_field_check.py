"""Exact initial-field check for the two spin-coherent branches in the topic comparison."""

import math

import torch

from models import attraction_loss, horizontal


def symmetric_states_and_magnetization(n):
    # Dicke basis indexed by the number of down spins.
    angle = math.pi / 8
    plus = torch.tensor([
        math.sqrt(math.comb(n, k)) * math.cos(angle)**(n-k) * math.sin(angle)**k
        for k in range(n + 1)
    ], dtype=torch.complex128)
    minus = plus * torch.tensor([(-1)**k for k in range(n + 1)])
    upper = torch.tensor([
        math.sqrt((n-k) * (k+1)) / n for k in range(n)
    ], dtype=plus.dtype)
    magnetization = torch.diag(upper, 1) + torch.diag(upper, -1)
    return plus, minus, magnetization


def field_on_minus(plus, minus, features, target_plus):
    # Undo the loss's batch average to recover the field on one excess-branch particle.
    particles = torch.stack([plus] * 8 + [minus] * 8).requires_grad_()
    target = torch.stack([plus] * target_plus + [minus] * (16 - target_plus))
    update, = torch.autograd.grad(-16 * attraction_loss(particles, target, features), particles)
    return horizontal(particles.detach(), update.detach())[-1]


def initial_response(n):
    plus, minus, magnetization = symmetric_states_and_magnetization(n)
    norms = []
    for feature in (torch.zeros_like(magnetization), magnetization):
        changed = field_on_minus(plus, minus, feature[None], 12)
        balanced = field_on_minus(plus, minus, feature[None], 8)
        norms.append(torch.linalg.vector_norm(changed - balanced).item())
    readout_gap = 0.25 * (torch.vdot(plus, magnetization @ plus)
                          - torch.vdot(minus, magnetization @ minus)).real.item()
    return readout_gap, *norms


if __name__ == "__main__":
    torch.set_num_threads(1)
    print("spins    magnetization_gap    projector_field    projector_and_magnetization")
    for size in (4, 8, 12, 16, 24, 32):
        gap, projector_field, magnetic_field = initial_response(size)
        print(f"{size:5d}    {gap:17.7g}    {projector_field:15.7g}    {magnetic_field:27.7g}")
