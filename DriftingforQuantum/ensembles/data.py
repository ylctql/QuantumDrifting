"""Ground-state targets and finite-copy, covariant pure-state tomography."""

from functools import lru_cache
import numpy as np
from scipy.linalg import eigh

TASKS = ("ising", "xxz", "phase_x", "phase_y")
I = np.eye(2)
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1])


def pauli(n, assignment):
    op = np.array([[1.]])
    for site in range(n):
        op = np.kron(op, assignment.get(site, I))
    return op


@lru_cache(None)
def chain(n, task):
    zz = sum(pauli(n, {i: Z, i + 1: Z}) for i in range(n - 1))
    if task == "ising":
        return -zz, -sum(pauli(n, {i: X}) for i in range(n)), np.arange(2**n)
    xy = sum(pauli(n, {i: a, i + 1: a}) for a in (X, Y) for i in range(n - 1)).real
    sector = np.array([i for i in range(2**n) if i.bit_count() == n // 2])
    ix = np.ix_(sector, sector)
    return xy[ix], zz[ix], sector


def states(rng, task, n, count):
    out = np.zeros((count, 2**n), dtype=np.complex128)
    if task.startswith("phase_"):
        # Equal-weight antipodal branches give exactly the same population mean.
        angle = rng.normal(0, 0.12, count) + np.pi * rng.integers(2, size=count)
        angle += np.pi / 2 if task == "phase_y" else 0
        out[:, 0] = 1 / np.sqrt(2)
        out[:, -1] = np.exp(1j * angle) / np.sqrt(2)
        return out
    base, term, sector = chain(n, task)
    bounds = (0.2, 2.) if task == "ising" else (-0.95, 2.)
    for j, coupling in enumerate(rng.uniform(*bounds, count)):
        _, v = eigh(base + coupling * term, subset_by_index=(0, 0), check_finite=False)
        out[j, sector] = v[:, 0]
    return out


def reconstruct(rng, source, copies):
    # Haar rank-one POVM d |v><v| dv. The Born tilt changes overlap^2
    # from Beta(1,d-1) to Beta(2,d-1); other directions remain Haar.
    d = source.shape[1]
    result = np.empty_like(source)
    for j, psi in enumerate(source):
        orth = rng.standard_normal((copies, d)) + 1j * rng.standard_normal((copies, d))
        orth -= (orth @ psi.conj())[:, None] * psi
        orth /= np.linalg.norm(orth, axis=1, keepdims=True)
        fidelity = rng.beta(2, d - 1, (copies, 1))
        outcome = np.sqrt(fidelity) * psi + np.sqrt(1 - fidelity) * orth
        scatter = outcome.T @ outcome.conj()
        _, v = eigh(scatter, subset_by_index=(d - 1, d - 1), check_finite=False)
        result[j] = v[:, 0]
    return result


@lru_cache(None)
def observables(n):
    # Shared training features. The transverse global strings are held out.
    train = [pauli(n, {i: X}) for i in range(n)]
    train.extend(pauli(n, {i: Z, i + 1: Z}) for i in range(n - 1))
    train.extend(pauli(n, {i: X, i + 1: X}) for i in range(n - 1))
    held = [pauli(n, {0: Z, n-1: Z}), pauli(n, {0: X, n-1: X}),
            pauli(n, {i: X for i in range(n)}),
            pauli(n, {i: Y if i == 0 else X for i in range(n)})]
    return np.asarray(train), np.asarray(held)


def dataset(task, n, seed, train_count, val_count, eval_count, copies, path):
    if path.exists():
        with np.load(path) as saved:
            return {k: saved[k] for k in saved.files}
    split = np.random.SeedSequence([seed, n, TASKS.index(task)]).spawn(6)
    r = [np.random.default_rng(s) for s in split]
    clean = states(r[0], task, n, train_count)
    train = reconstruct(r[1], clean, copies)
    val = reconstruct(r[2], states(r[3], task, n, val_count), copies) if val_count else clean[:0]
    test = states(r[4], task, n, eval_count)
    opposite = "phase_y" if task == "phase_x" else "phase_x"
    decoy = states(r[5], opposite, n, eval_count) if task.startswith("phase_") else test[:0]
    data = dict(train=train, val=val, test=test, decoy=decoy,
                recon_fidelity=np.mean(abs((clean.conj() * train).sum(1)) ** 2))
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(path)
    return data
