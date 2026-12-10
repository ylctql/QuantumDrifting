"""Finite-copy comparison on the span of |0...0> and |1...1>. Requires NumPy."""

import numpy as np


def project_bloch(vectors):
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(1.0, lengths)


def estimate_logical_moments(rng, truth, counts):
    plus = rng.binomial(counts, (1.0 + truth) / 2.0)
    # An unobserved coordinate gets the minimum-norm estimate of zero.
    return np.divide(2 * plus - counts, counts, out=np.zeros_like(truth), where=counts > 0)


def trace_distance(left, right):
    # The isometric encoding preserves the trace distance of the logical states.
    return np.linalg.norm(left - right, axis=-1) / 2.0


def main():
    rng = np.random.default_rng(20261128)
    targets, copies = 512, 600
    directions = rng.normal(size=(targets, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    truth = directions * (0.9 * rng.random((targets, 1)) ** (1 / 3))
    initial = np.array([0.13, -0.24, 0.08])
    # Paired resampling over independently drawn target states and their outcomes.
    bootstrap = rng.integers(targets, size=(4000, targets))
    print(f"{targets} targets, {copies} copies per target and measurement strategy")
    print("qubits  random_LS  logical_LS  logical_drift  random_minus_logical [95% CI]")
    for qubits in (4, 8, 12):
        # Any measured Z reveals logical Z. With no Z, the product of the
        # outcomes measures signed logical X (even number of Ys) or Y (odd).
        # These probabilities aggregate all 3**qubits bases, including aliases.
        transverse = (2 / 3) ** qubits
        axis_prob = [transverse / 2, transverse / 2, 1 - transverse]
        random_counts = rng.multinomial(copies, axis_prob, size=targets)
        balanced_counts = np.full((targets, 3), copies // 3)
        random_moments = estimate_logical_moments(rng, truth, random_counts)
        logical_moments = estimate_logical_moments(rng, truth, balanced_counts)
        random_error = trace_distance(project_bloch(random_moments), truth)
        logical_fit = project_bloch(logical_moments)
        logical_error = trace_distance(logical_fit, truth)
        # Unit step for the Euclidean logical-moment loss, followed by the
        # projection onto physical states, with exact model-side expectations.
        drift_fit = project_bloch(initial + (logical_moments - initial))
        np.testing.assert_allclose(drift_fit, logical_fit, atol=1e-14, rtol=0)
        drift_error = trace_distance(drift_fit, truth)
        delta = random_error - logical_error
        lo, hi = np.quantile(delta[bootstrap].mean(axis=1), [0.025, 0.975])
        print(f"{qubits:6}  {random_error.mean():9.4f}  {logical_error.mean():10.4f}"
              f"  {drift_error.mean():13.4f}  {delta.mean():.4f} [{lo:.4f}, {hi:.4f}]")


if __name__ == "__main__":
    main()
