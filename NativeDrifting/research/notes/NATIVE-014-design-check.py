"""Design calculations only, with no fitted models or confirmation data."""
from itertools import combinations, product
from math import cos, pi, sin, sqrt
from statistics import NormalDist

import numpy as np
from scipy.stats import t, wishart


def feature_matrix(points, capacity):
    if capacity == 4:
        modes = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    else:
        modes = list(product(range(capacity // 4), range(2), range(2)))
    return np.array([
        [np.prod([1 if r == 0 else sqrt(2) * cos(pi * r * z)
                  for z, r in zip(point, mode)]) / sqrt(capacity)
         for mode in modes] for point in points
    ])


def anchors(capacity):
    if capacity == 4:
        return [tuple(.75 if axis in pair else .25 for axis in range(3))
                for pair in [(), *combinations(range(3), 2)]]
    shape = (capacity // 4, 2, 2)
    return list(product(*[[(i + .5) / n for i in range(n)] for n in shape]))


def phase_score(capacity):
    # Rz angles uniform on [-1, 1], shifted to [0, length] for integration.
    length = 2
    y = (np.arange(capacity) + .5) * length / capacity
    within_teacher = 4 / length - 8 * sin(length / 2) / length**2
    cross = np.mean(2 / length * (2 - np.cos(y / 2) - np.cos((length - y) / 2)))
    within_student = np.mean(np.abs(np.sin((y[:, None] - y[None, :]) / 2)))
    return (2 * cross - within_teacher - within_student) / within_teacher


def planned_teachers(sd):
    for n in range(64, 4097, 16):
        crit = t.ppf(1 - .05 / (2 * 21), n - 1)
        se = sd / sqrt(n)
        if crit * se <= .015 and (crit + NormalDist().inv_cdf(.9)) * se <= .02:
            return n
    raise ValueError("Required sample size exceeds calculation range")


def stability_scenarios(n, sd, correlation=.70, trials=10_000):
    """One rule, two K contrasts per teacher, independent teachers across size cells."""
    rng = np.random.default_rng(140014)
    sizes = np.array([2, 2, 1, 2, 1, 2])
    family_of = np.repeat(np.arange(len(sizes)), sizes)
    family_weights = (family_of[None, :] == np.arange(6)[:, None]) / sizes[:, None]
    suite_weights = family_weights.mean(axis=0)
    cov = sd**2 * np.array([[1, correlation], [correlation, 1]])
    cells = len(family_of)
    noise = rng.multivariate_normal([0, 0], cov / n, size=(trials, cells))
    # Under multivariate normal sampling, the sample mean and covariance are independent.
    estimate_cov = wishart.rvs(n - 1, cov, size=trials * cells, random_state=rng)
    estimate_cov = estimate_cov.reshape(trials, cells, 2, 2) / ((n - 1) * n)
    crit = t.ppf(1 - .05 / (2 * 21), n - 1)
    cell_var = estimate_cov.mean(axis=(2, 3))
    family_margin = crit * np.sqrt(cell_var @ (family_weights**2).T)
    suite_margin = crit * np.sqrt(cell_var @ (suite_weights**2))
    k_var = estimate_cov.diagonal(axis1=2, axis2=3)
    k_margin = crit * np.sqrt(np.einsum("tck,c->tk", k_var, suite_weights**2))
    scenarios = {
        "homogeneous": [-.04] * 6,
        "near practical boundary": [-.025] * 6,
        "two discrete families reverse": [.04, .04, -.08, -.08, -.08, -.08],
        "null": [0.] * 6,
        "practical boundary": [-.02] * 6,
    }
    for label, truth in scenarios.items():
        differences = noise + np.array(truth)[family_of, None]
        family = differences.mean(axis=2) @ family_weights.T
        suite = family.mean(axis=1)
        k_means = np.einsum("tck,c->tk", differences, suite_weights)
        leave_one_out = (6 * suite[:, None] - family) / 5
        upper = family + family_margin
        stable = ((suite + suite_margin < -.02)
                  & (k_means + k_margin < 0).all(axis=1)
                  & ((upper < 0).sum(axis=1) >= 5)
                  & (upper < .02).all(axis=1)
                  & (leave_one_out < 0).all(axis=1))
        print(f"N={n}  SD={sd:.2f}  {label}: suite win="
              f"{np.mean(suite + suite_margin < -.02):.4f}  stable={stable.mean():.4f}")


if __name__ == "__main__":
    for k in (4, 8, 16):
        basis = feature_matrix(anchors(k), k)
        np.testing.assert_allclose(basis @ basis.T, np.eye(k), atol=1e-12)
        print(f"K={k:2d}  orthogonal grid verified  phase score={phase_score(k):.6f}")
    for sigma in (.04, .06, .08):
        print(f"Planning SD={sigma:.2f}  required teachers/cell={planned_teachers(sigma)}")
    for n in (64, 128, 256):
        fits = 10 * n * 2 * 2 * 2 * 2
        print(f"N={n:3d}  fits={fits:,}  teacher cap={fits * 2**18:,}"
              f"  total readout cap={fits * 2**20:,}")
    for n in (64, 176):
        stability_scenarios(n, .06)
