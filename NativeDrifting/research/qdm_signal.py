"""NATIVE-029. Deterministic algebra checks only. No training or scoring data."""
from itertools import product
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from distill_circuits import I, X, Y, Z, circuit, tensor
from scale_chain import models, overlap
from shared_circuits import circuits
from shared_training import bell_success


def sinc(x):
    return math.sin(x) / x


RADIUS = .30
ODD = (1 - sinc(2 * RADIUS)) / 2
RX_MAX = RADIUS + .62 * math.sqrt(2)
RHO = 1 - ODD * math.cos(RX_MAX / 2)**2


def screen(f, cap=120):
    """Poisson(2) success before retry, with 8 reads reserved for shifts."""
    term = total = math.exp(-2)
    for k in range(1, cap + 1):
        term = term * (2 * f) / k
        total = total + term
    return total


def rotation_z(angle):
    return np.diag(np.exp(-.5j * angle * np.array([1, -1])))


def local_feature(u, n):
    """Unit vector for the local Bell kernel, including its identity term."""
    cols = [I for _ in range(n)]
    blocks = [np.eye(2**n)] * n
    for i in range(n):
        for pauli in (X, Y, Z):
            cols[i] = pauli
            blocks.append(u @ tensor(cols) @ u.conj().T)
        cols[i] = I
    return np.stack(blocks).ravel() / math.sqrt(4 * n * 2**n)


def one_site(rx, offset):
    """Choi vectors in the cosine, sine and flip basis."""
    even = np.array([1, 0, 0, 1]) / math.sqrt(2)
    odd = -1j * np.array([1, 0, 0, -1]) / math.sqrt(2)
    flip = -1j * np.array([0, 1, 1, 0]) / math.sqrt(2)
    c, s = math.cos(rx / 2), math.sin(rx / 2)
    basis = np.column_stack([c * even, c * odd, s * flip])
    phases = np.kron(rotation_z(offset), rotation_z(offset))
    mat = phases @ basis
    moments = np.array([[1 - ODD, 0, sinc(RADIUS)], [0, ODD, 0], [sinc(RADIUS), 0, 1]])
    return mat @ moments @ mat.conj().T


def bias_grid(n):
    # Symmetric three-node rule exact for harmonics 0, ±1, ±2.
    first, second = sinc(RADIUS), 1 - ODD
    x = (first - second) / (1 - first)
    prob = (1 - first) / (1 - x)
    idx = np.array(list(product(range(3), repeat=n)))
    angles = np.array([-math.acos(x), 0., math.acos(x)])[idx]
    weights = np.array([prob / 2, 1 - prob, prob / 2])[idx].prod(axis=1)
    return angles, weights


def chain_checks(n, cfg, err, bound, diff):
    rng = np.random.default_rng([cfg["seed"], n])
    teacher, student = models((cfg["seed"], n), n)
    query = student.draw(rng, 1)[0]
    t = teacher.draw(rng, 1)[0]
    h, d = 3 * n - 1, 2**n
    err["tied"] = np.max(abs(t[:h] - t[h:]))
    bound["rx"] = np.max(abs(t[:n])) - RX_MAX
    q, y = circuits(np.stack([query, t]), n)
    err["dense"] = np.max(abs(circuit(t, n) - y))
    err["born"] = abs(overlap.py_func(query, t, n) - abs(np.vdot(q, y) / d)**2)
    err["feature"] = abs(np.vdot(local_feature(q, n), local_feature(y, n))
                         - bell_success(q[None], y[None], True)[0])
    delta = np.eye(2 * h)
    for local in (False, True):
        def read(a):
            return bell_success(circuits(a, n), np.broadcast_to(y, (len(a), d, d)), local)
        def change(step):
            return read(query + delta * step) - read(query - delta * step)
        diff[str(local)] = np.max(abs(change(np.pi / 2) - change(cfg["step"]) / cfg["step"]))

    # Keep the other angles fixed. Vary the SAME bias in both teacher layers.
    offset = t[n:2*n] - teacher.weights[0, n:2*n] / 2
    nodes, weights = bias_grid(n)
    half = np.tile(t[:h], (len(nodes), 1))
    half[:, n:2*n] = offset + nodes
    dense = circuits(np.tile(half, (1, 2)), n)
    flat = dense.reshape(len(nodes), -1) / math.sqrt(d)
    direct = flat.T @ (weights[:, None] * flat.conj())
    sites = [one_site(x, z) for x, z in zip(t[:n], offset, strict=True)]
    # Reorder (out_1,in_1,...,out_n,in_n) into two whole registers.
    axes = list(range(0, 2*n, 2)) + list(range(1, 2*n, 2))
    middle = tensor(sites).reshape([2] * (4*n)).transpose(axes + [i+2*n for i in axes])
    e = circuit(np.r_[np.zeros(2*n), t[2*n:h]], n)
    r = circuit(np.r_[t[:n], np.zeros(h-n)], n)
    trans = np.kron(e, (e @ r).T)
    predicted = trans @ middle.reshape(d*d, d*d) @ trans.conj().T
    err["average"] = np.max(abs(predicted - direct))
    # Compute nonzero spectrum on the smaller Gram matrix.
    bank = flat * np.sqrt(weights[:, None])
    largest = np.linalg.eigvalsh(bank @ bank.conj().T)[-1]
    err["spectrum"] = abs(largest - math.prod(np.linalg.eigvalsh(a)[-1] for a in sites))
    bound["spectrum"] = largest - RHO**n

    # Two alternative adaptive second queries on the SAME teacher event.
    probes = circuits(query + np.pi / 2 * delta[:3], n).reshape(3, -1)
    p, fail, hit = abs(probes.conj() @ flat.T / math.sqrt(d))**2
    law = np.array([(1-p)*(1-fail), (1-p)*fail, p*(1-hit), p*hit]) @ weights
    tv = np.linalg.norm(law - [1, 0, 0, 0], 1) / 2
    err["coupling"] = abs(tv - weights @ (p + (1-p)*fail))
    bound["union"] = tv - weights @ (p + fail)
    bound["two_reads"] = tv - 2 * RHO**n
    return dict(n=n, lambda_max=float(largest), ceiling=RHO**n, tv=float(tv))


def parity_checks(n, rng, err):
    words = np.array(list(product((0, 1), repeat=n)))
    sign = (-1.)**words.sum(axis=1)
    probs = 2 * sign / len(words)
    local = 1 - np.mean(words[:, None, :] != words[None, :, :], axis=2)
    exact = 4 * ((1 - math.exp(-2/n)) / 2)**n
    err["parity_kernel"] = abs(probs @ np.exp(2*(local-1)) @ probs - exact)
    # A product of n-1 local read likelihoods cannot see n-bit parity.
    sources = np.stack([tensor([(I, Z)[b] for b in w]) for w in words])
    path = np.ones(len(words))
    for k in range(n-1):
        u = circuit(rng.normal(size=6*n-2), n)
        p = bell_success(np.broadcast_to(u, sources.shape), sources, True)
        path *= p if k % 2 else 1-p
    err["parity_transcript"] = abs(probs @ path)


def sign_field(u, t):
    same = .75 + .25 * math.cos((u-t)/2)**2
    opposite = .25 * math.cos((u+t)/2)**2
    p = screen(same) / (screen(same) + screen(opposite))
    return p * math.sin(t-u) - (1-p) * math.sin(t+u)


def anchor_checks(cfg, err, bound, diff):
    # Three reference sites and one variable site. Exact dense shifted reads.
    def branch(t):
        return tensor([rotation_z(math.pi / 2)] * 3 + [rotation_z(t)])
    grid = np.linspace(-np.pi/12, np.pi/12, 9)
    residuals, slopes = [], []
    for u, t in product(grid, repeat=2):
        events = np.stack([branch(t), branch(t).conj()])
        def prob(delta):
            return bell_success(np.stack([branch(u+delta)]*2), events, True)
        weights = screen(prob(0))
        actual = 4 * weights @ (prob(np.pi/2) - prob(-np.pi/2)) / weights.sum()
        residuals.append(abs(actual - sign_field(u, t)))
        h = cfg["step"]
        slopes.append((sign_field(u, t+h)-sign_field(u, t-h))/(2*h))
    err["anchored"] = max(residuals)
    bound["slope"] = .1 - min(slopes)
    diff["center_vs_slope"] = abs(slopes[len(slopes)//2] -
                                 (screen(1) - screen(.25)) / (screen(1) + screen(.25)))
    return min(slopes)


def run(cfg):
    errors, violations, derivatives, spectra = {}, {}, {}, []
    for n in cfg["widths"]:
        err, bound, diff = {}, {}, {}
        spectra.append(chain_checks(n, cfg, err, bound, diff))
        parity_checks(n, np.random.default_rng([cfg["seed"], n, 1]), err)
        for table, row in [(errors, err), (violations, bound), (derivatives, diff)]:
            for name, value in row.items():
                table[name] = max(table.get(name, 0.), float(value))
    slope = anchor_checks(cfg, errors, violations, derivatives)
    metrics = dict(max_identity_error=max(errors.values()), max_bound_violation=max(violations.values()),
                   max_derivative_error=max(derivatives.values()), widths_checked=len(spectra),
                   training_reads=0)
    return dict(metrics=metrics, rho=RHO, odd=ODD, spectra=spectra, min_grid_slope=slope,
                identity_errors=errors, violations=violations, derivative_errors=derivatives)


if __name__ == "__main__":
    print(json.dumps(run(json.load(sys.stdin)["settings"]), allow_nan=False))
