"""Development-only checks for the Bell-source copy-cost study.

Print the target-side acceptance envelope, the cost of pooled label requests,
and an exact-state one-step diagnostic at matched output displacement. No
confirmation sources or test observables are read. No shot efficiency is
inferred from an exact-state calculation.
"""

import math
import sys
import time

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from projected_circuit import Circuit
from projected_source import VALID, check_source, features, target


BANDWIDTHS = (0.5, 1.0, 2.0, 4.0)
SEEDS = range(45101, 45109)
STEP = 0.02


def controls(pair):
    return [[*pair, 2 * basis - 1] for basis in (0, 1)]


def ensembles(model, conditions):
    return torch.stack([model(condition) for condition in conditions])


def true_states(pair):
    return torch.as_tensor(np.stack([target(pair, b) for b in (0, 1)]), dtype=torch.complex64)


def moment_error(model, conditions, truth):
    states = ensembles(model, conditions).detach().numpy()
    moments = np.stack([(features(group, VALID) ** 2).mean(axis=0) for group in states])
    return float(np.sqrt(np.mean((moments - truth) ** 2)))


def direction(model, conditions, truth, bandwidth, normalized):
    query = ensembles(model, conditions)
    pools = (truth, query.detach())
    terms = []
    for pool in pools:
        overlap = (query @ pool.mH).abs().square()
        mass = torch.exp(bandwidth * (overlap - 1)).mean(dim=-1)
        terms.append(mass.log() if normalized else mass)
    gradient = torch.autograd.grad((terms[0] - terms[1]).mean(), tuple(model.parameters()))
    vector = parameters_to_vector(gradient).detach()
    return vector / torch.linalg.vector_norm(vector)


@torch.no_grad()
def matched_step(model, base, vector, conditions, reference):
    # Horizontal log map; its norm is the exact ray angle in [0, pi/2].
    def displacement(scale):
        vector_to_parameters(base + scale * vector, model.parameters())
        new = ensembles(model, conditions).to(torch.complex128)
        new = torch.nn.functional.normalize(new, dim=-1)
        overlap = (reference.conj() * new).sum(-1, keepdim=True)
        aligned = new * overlap.conj() / overlap.abs().clamp_min(1e-15)
        residual = aligned - overlap.abs() * reference
        sine = residual.norm(dim=-1, keepdim=True)
        angle = torch.atan2(sine, overlap.abs())
        tangent = residual * angle / sine.clamp_min(1e-15)
        return float(angle.square().mean().sqrt()), tangent.flatten()

    low, high = 0.0, 0.125
    for _ in range(12):
        if displacement(high)[0] >= STEP:
            break
        high *= 2
    else:
        raise RuntimeError("Could not bracket the matched step")
    for _ in range(13):
        mid = (low + high) / 2
        if displacement(mid)[0] < STEP:
            low = mid
        else:
            high = mid
    distance, tangent = displacement((low + high) / 2)
    if abs(distance - STEP) > 1e-4:
        raise RuntimeError(f"Unmatched output step {distance}")
    return tangent


def main():
    torch.set_num_threads(1)
    check_source()
    print("lambda | lower upper h_P for every query")
    for lam in BANDWIDTHS:
        print(f"{lam:g} | {math.exp(-7*lam/8):.6f} {(1+7*math.exp(-lam))/8:.6f}")
    print("pending distinct labels | mean source starts per delivered copy")
    for k in (1, 2, 4, 8):
        print(f"{k} | {8 * sum(1/j for j in range(1, k+1)) / k:.6f}")
    stats = {lam: [] for lam in BANDWIDTHS}
    start = time.monotonic()
    try:
        for index, seed in enumerate(SEEDS, 1):
            torch.manual_seed(seed)
            train_pair, valid_pair = np.random.default_rng(seed).uniform(-1, 1, (2, 2))
            train, valid = controls(train_pair), controls(valid_pair)
            model = Circuit()
            truth = true_states(train_pair)
            desired = np.stack([(features(group, VALID) ** 2).mean(0) for group in true_states(valid_pair).numpy()])
            base = parameters_to_vector(model.parameters()).detach().clone()
            reference = torch.nn.functional.normalize(ensembles(model, train).detach().to(torch.complex128), dim=-1)
            initial = moment_error(model, valid, desired)
            for lam in BANDWIDTHS:
                gains, tangents = [], []
                for normalized in (True, False):
                    vector_to_parameters(base.clone(), model.parameters())
                    vector = direction(model, train, truth, lam, normalized)
                    tangents.append(matched_step(model, base, vector, train, reference))
                    gains.append(initial - moment_error(model, valid, desired))
                first, second = tangents
                cosine = torch.vdot(first, second).real / (first.norm() * second.norm())
                angle = math.degrees(math.acos(float(cosine.clamp(-1, 1))))
                stats[lam].append((angle, gains[0], gains[1]))
            if sys.stderr.isatty():
                elapsed = time.monotonic() - start
                print(f"\rDevelopment matched steps {index}/{len(SEEDS)}  {elapsed:.1f}s  "
                      f"ETA {elapsed*(len(SEEDS)-index)/index:.1f}s", end="", file=sys.stderr, flush=True)
    finally:
        if sys.stderr.isatty():
            print(file=sys.stderr)
    print("lambda | median tangent angle (deg) | median paired gain A-B | A lower final RMSE | A/B improve")
    for lam, rows in stats.items():
        angles, gains_a, gains_b = np.array(rows).T
        delta = gains_a - gains_b
        print(f"{lam:g} | {np.median(angles):.3f} | {np.median(delta):+.7f} | "
              f"{sum(delta > 0)}/{len(delta)} | {sum(gains_a > 0)}/{sum(gains_b > 0)}")


if __name__ == "__main__":
    main()
