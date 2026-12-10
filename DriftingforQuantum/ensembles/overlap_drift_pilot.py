"""One-qubit shot simulation of a normalized overlap drift, with analytic checks.

P is the uniform Z basis. Q(theta) is the uniform Ry(theta)-rotated Z basis.
An additional third-moment check uses a rotated set of three equally spaced rays.
The simulator uses Born probabilities to draw measurement outcomes. The update
sees only those outcomes, can request fresh copies of the same anchor, and
freezes the reference ensemble during each step. No measurement noise model
beyond finite sampling is imposed. All Poisson-design shots are charged,
including those of rejected candidates. Requires Python and NumPy.
"""

import argparse
import sys
import time
from dataclasses import dataclass

import numpy as np


@dataclass
class Counts:
    proposals: int = 0
    anchor_copies: int = 0


def fidelity(probe, anchor):
    return np.cos((probe - anchor) / 2) ** 2


def exact_pullback(theta, bandwidth):
    return -0.5 * bandwidth * np.sin(theta) * np.tanh(0.5 * bandwidth * np.cos(theta))


def exact_kernel_mass(theta, bandwidth):
    return np.exp(-bandwidth / 2) * np.cosh(bandwidth * np.cos(theta) / 2)


def overlap_coin(mean_overlap, route):
    return mean_overlap if route == "inverse" else (1 + mean_overlap) / 2


def tilted_anchors(probes, reference_angle, bandwidth, route, rng, branches):
    """Run an independent rejection sampler per query. Empty tests accept."""
    accepted = np.empty_like(probes)
    pending = np.arange(len(probes))
    rate = bandwidth if route == "inverse" else 2 * bandwidth
    counts = Counts()
    while pending.size:
        angles = reference_angle + (2 * np.pi / branches) * rng.integers(branches, size=pending.size)
        trials = rng.poisson(rate, size=pending.size)
        probability = overlap_coin(fidelity(probes[pending], angles), route)
        # Conditional on the same anchor, these tests use independent copies.
        passes = rng.binomial(trials, probability) == trials
        accepted[pending[passes]] = angles[passes]
        counts.proposals += pending.size
        counts.anchor_copies += int(trials.sum())
        pending = pending[~passes]
    return accepted, counts


def shifted_derivative(probes, anchors, route, rng):
    plus = overlap_coin(fidelity(probes + np.pi / 2, anchors), route)
    minus = overlap_coin(fidelity(probes - np.pi / 2, anchors), route)
    difference = rng.binomial(1, plus) - rng.binomial(1, minus)
    # On the SWAP route one observation of F is twice the bit minus one.
    return difference * (0.5 if route == "inverse" else 1.0)


def draw_update(theta, bandwidth, route, size, rng, branches=2):
    probes = theta + (2 * np.pi / branches) * rng.integers(branches, size=size)
    terms, counts = [], []
    for reference_angle in (0.0, theta):
        anchors, cost = tilted_anchors(probes, reference_angle, bandwidth, route, rng, branches)
        terms.append(shifted_derivative(probes, anchors, route, rng))
        cost.anchor_copies += 2 * size
        counts.append(cost)
    return bandwidth * (terms[0] - terms[1]), counts


def check_deterministic(bandwidth):
    step = 1e-5
    for theta in (0.0, 0.1, 0.65, np.pi / 2, 2.0):
        # The query moves and both anchor pools remain frozen.
        def log_ratio(angle):
            return (np.log(exact_kernel_mass(angle, bandwidth))
                    - np.log(exact_kernel_mass(angle - theta, bandwidth)))

        numerical = (log_ratio(theta + step) - log_ratio(theta - step)) / (2 * step)
        np.testing.assert_allclose(numerical, exact_pullback(theta, bandwidth), atol=1e-8)
    np.testing.assert_allclose(exact_pullback(np.pi / 2, bandwidth), 0.0, atol=1e-14)


def check_three_rays(seed, draws, bandwidth):
    theta = np.pi / 6
    target = (2 * np.pi / 3) * np.arange(3)
    # Compare full moment operators, independently of the training kernel.
    def moment(angles, order):
        kets = np.stack([np.cos(angles / 2), np.sin(angles / 2)], axis=1)
        powers = []
        for ket in kets:
            state = np.outer(ket, ket)
            tensor = state
            for _ in range(1, order):
                tensor = np.kron(tensor, state)
            powers.append(tensor)
        return np.mean(powers, axis=0)

    gaps = [np.linalg.norm(moment(target, r) - moment(target + theta, r)) for r in (1, 2, 3)]
    np.testing.assert_allclose(gaps[:2], 0.0, atol=1e-14)
    np.testing.assert_allclose(gaps[2], 0.25, atol=1e-14)
    weights = np.exp(bandwidth * (fidelity(theta, target) - 1))
    exact = -0.5 * bandwidth * np.average(np.sin(theta - target), weights=weights)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2]))
    scores, counts = draw_update(theta, bandwidth, "inverse", draws, rng, branches=3)
    print(f"three rays rotated by pi/6: first three HS moment gaps {np.array(gaps).round(6)}")
    print(f"three-ray pullback: exact {exact:+.6f}, inverse {scores.mean():+.6f}"
          f" (SE {scores.std(ddof=1)/np.sqrt(draws):.6f}); copies P/Q {counts[0].anchor_copies}/{counts[1].anchor_copies}")


def paired_control(seed, bandwidth, theta0, repeats=24, steps=60, proposals=64):
    """Fixed parallel measurement blocks, exactly paired P and Q copy budgets.

    By basis symmetry either query branch gives the same population update.
    One arm estimates each tilted mean from accepted proposals; an empty pool
    contributes zero (counted below). The second arm estimates the unnormalized
    witness gradient, i.e. descent on half the squared MMD with the same kernel.
    Both schedule both shifted measurements for every proposal, even on rejects.
    """
    outcomes, budgets = [], []
    empty_pools = 0
    # Match expected first-step displacement before comparing trajectories.
    rates = np.array([0.2, 0.2 / exact_kernel_mass(theta0, bandwidth)])
    shape = (2, proposals)
    for stream in np.random.SeedSequence([seed, 1]).spawn(repeats):
        rng = np.random.default_rng(stream)
        angles = np.full(2, theta0)
        cost = np.zeros(2, dtype=np.int64)
        for _ in range(steps):
            latent_angles = np.pi * rng.integers(2, size=shape)
            copies = rng.poisson(bandwidth, size=shape)
            cost += copies.sum(axis=1) + 2 * proposals
            trials = rng.random((*shape, int(copies.max())))
            used = np.arange(trials.shape[-1]) < copies[..., None]
            plus, minus = rng.random(shape), rng.random(shape)
            for arm, theta in enumerate(angles.copy()):
                anchors = latent_angles + np.array([[0.0], [theta]])
                overlap = fidelity(theta, anchors)
                accepted = np.all(~used | (trials < overlap[..., None]), axis=-1)
                pos = plus < fidelity(theta + np.pi / 2, anchors)
                neg = minus < fidelity(theta - np.pi / 2, anchors)
                slope = 0.5 * (pos.astype(float) - neg)
                total = (accepted * slope).sum(axis=1)
                if arm == 0:
                    accepted_count = accepted.sum(axis=1)
                    empty_pools += int((accepted_count == 0).sum())
                    direction = total / np.maximum(accepted_count, 1)
                else:
                    direction = total / proposals
                angles[arm] += rates[arm] * bandwidth * (direction[0] - direction[1])
        outcomes.append(np.sin(angles) ** 2)
        budgets.append(cost)
    errors = np.array(outcomes)
    delta = errors[:, 0] - errors[:, 1]
    print(f"paired fixed-block training: {repeats} seeds, {steps} steps, {proposals} proposals/side/step")
    print(f"median final moment error, normalized vs same-kernel MMD: {np.median(errors[:, 0]):.6f}"
          f" vs {np.median(errors[:, 1]):.6f}; normalized lower on {int((delta < 0).sum())}/{repeats}")
    print(f"mean paired error difference {delta.mean():+.6f} (SE {delta.std(ddof=1)/np.sqrt(repeats):.6f});"
          f" mean identical P/Q copy budgets per arm {np.mean(budgets, axis=0).round(1)}; empty pools {empty_pools}")


def run(seed, draws):
    bandwidth, initial_angle = 2.0, np.pi / 3
    check_deterministic(bandwidth)
    print(f"lambda={bandwidth:g}, seed={seed}, draws per angle/route={draws}, finite differences OK")
    print("route   theta     exact       measured      MC_SE   acceptance P/Q    anchor copies P/Q")
    stage_seeds = np.random.SeedSequence(seed).spawn(7)
    stages = iter(stage_seeds)
    for route in ("inverse", "swap"):
        for angle in (0.0, initial_angle, np.pi / 2):
            scores, counts = draw_update(angle, bandwidth, route, draws, np.random.default_rng(next(stages)))
            pos, neg = counts
            se = scores.std(ddof=1) / np.sqrt(draws)
            print(f"{route:7s} {angle:5.3f} {exact_pullback(angle, bandwidth):+10.6f}"
                  f" {scores.mean():+12.6f} {se:10.6f}   {draws/pos.proposals:.3f}/{draws/neg.proposals:.3f}"
                  f"     {pos.anchor_copies}/{neg.anchor_copies}")

    steps, batch, learning_rate = 60, 128, 0.2
    theta = initial_angle
    rng = np.random.default_rng(next(stages))
    total = np.zeros(2, dtype=np.int64)
    start = time.monotonic()
    interactive = sys.stderr.isatty()
    try:
        for index in range(1, steps + 1):
            scores, counts = draw_update(theta, bandwidth, "inverse", batch, rng)
            total += [cost.anchor_copies for cost in counts]
            theta += learning_rate * scores.mean()
            if interactive and (index % 5 == 0 or index == steps):
                elapsed = time.monotonic() - start
                print(f"\rTraining {index}/{steps}, {elapsed:.1f}s, ETA {elapsed*(steps-index)/index:.1f}s",
                      end="", file=sys.stderr, flush=True)
    finally:
        if interactive:
            print(file=sys.stderr)
    print(f"inverse training, {steps} steps x {batch} query draws: theta {initial_angle:.6f} -> {theta:.6f}")
    print(f"held-out analytic Z second-moment error: {np.sin(initial_angle)**2:.6f} -> {np.sin(theta)**2:.6f}")
    print(f"training anchor copies P/Q: {total[0]}/{total[1]} (inverse probe gates counted once per copy)")
    paired_control(seed, bandwidth, initial_angle)
    check_three_rays(seed, draws, bandwidth)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--draws", type=int, default=32768)
    args = parser.parse_args()
    if args.draws < 2 or args.seed < 0:
        parser.error("--draws must be at least 2 and --seed must be nonnegative")
    run(args.seed, args.draws)
