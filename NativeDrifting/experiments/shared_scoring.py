"""Independent, exact-simulator scoring of held-out unitary distributions."""
from functools import lru_cache

import numpy as np
from scipy.optimize import linear_sum_assignment

from distill_circuits import I, X, Y, Z, overlaps, product_inputs, tensor
from shared_circuits import CELLS, Student, Teacher, rng_for


def fidelity(a, b):
    # Block pair products, including for 1024-event score panels.
    out = np.empty((len(a), len(b)))
    for start in range(0, len(a), 128):
        out[start:start+128] = overlaps(a[start:start+128], b)
    return np.clip(out, 0, 1)


def off_diagonal(mat):
    n = len(mat)
    return float((mat.sum()-np.trace(mat))/(n*(n-1)))


@lru_cache(2)
def teacher_for(stage_seed, cell, instance):
    return Teacher(cell, rng_for(stage_seed, cell, instance, 1))


@lru_cache(4)
def spread(stage_seed, cell, instance):
    teacher = teacher_for(stage_seed, cell, instance)
    if teacher.bank is not None:
        d = np.sqrt(1-fidelity(teacher.bank, teacher.bank))
        np.fill_diagonal(d, 0)
        return float(teacher.mass @ d @ teacher.mass)
    if teacher.family == "phase":
        length = 2*teacher.width
        return 4/length - 8*np.sin(length/2)/length**2
    rng = rng_for(stage_seed, cell, instance, 6)
    total = 0.
    for _ in range(64):
        a, b = teacher.draw(rng, 64), teacher.draw(rng, 64)
        f = abs(np.einsum("bij,bij->b", a.conj(), b)/teacher.d)**2
        total += np.sqrt(1-np.clip(f, 0, 1)).sum()
    return float(total/4096)


@lru_cache(2)
def probes(stage_seed, cell, instance):
    n = CELLS[cell][1]
    rng = rng_for(stage_seed, cell, instance, 7)
    inputs = product_inputs(n, 64, rng)
    paulis = []
    for _ in inputs:
        sites = [I]*n
        sites[rng.integers(n)] = (X, Y, Z)[rng.integers(3)]
        paulis.append(tensor(sites))
    return inputs, np.stack(paulis)


def observables(mats, inputs, paulis):
    # 32 probe pairs, each pair is applied to the same event.
    outputs = mats @ inputs.T
    acted = np.einsum("pij,bjp->bip", paulis, outputs, optimize=True)
    means = (acted.conj()*outputs).real.sum(axis=1)
    return (means[:, :32]*means[:, 32:]).mean(axis=0), means[:, :32].mean(axis=0)*means[:, 32:].mean(axis=0)


@lru_cache(2)
def target_panel(stage_seed, cell, instance, budget, panel, size):
    teacher = teacher_for(stage_seed, cell, instance)
    mats = teacher.draw(rng_for(stage_seed, cell, instance, 8, budget, panel), size)
    f = fidelity(mats, mats)
    return mats, off_diagonal(np.sqrt(1-f)), float(np.mean(f*f)), observables(mats, *probes(stage_seed, cell, instance))


def score_point(stage_seed, cell, instance, replica, architecture, weights, budget, size):
    teacher = teacher_for(stage_seed, cell, instance)
    normalizer = spread(stage_seed, cell, instance)
    weights = np.asarray(weights)
    student = Student(architecture, weights, teacher.n)
    student.weights = weights
    panels = []
    for panel in range(2):
        a, within_a, a2, probe_a = target_panel(stage_seed, cell, instance, budget, panel, size)
        b = student.draw(rng_for(stage_seed, cell, instance, replica, 9, budget, panel), size)
        cross, within = fidelity(a, b), fidelity(b, b)
        energy = (2*np.sqrt(1-cross).mean()-within_a-off_diagonal(np.sqrt(1-within)))/normalizer
        row, col = linear_sum_assignment(1-cross)
        probe_b = observables(b, *probes(stage_seed, cell, instance))
        out = dict(energy=float(energy), ot=float(1-cross[row, col].mean()),
                   moment2_hs=float(np.sqrt(max(0, a2+(within**2).mean()-2*(cross**2).mean()))),
                   replay_rmse=[float(np.sqrt(np.mean((x-y)**2))) for x, y in zip(probe_a, probe_b)])
        if teacher.family == "phase":
            def contrast(mats, power):
                plus = np.linalg.matrix_power(mats, power).sum(axis=2)/np.sqrt(2)
                return (2*plus[:, 0].conj()*plus[:, 1]).mean()
            out["ramsey_errors"] = [float(abs(contrast(a, p)-contrast(b, p))) for p in (1, 2, 4, 8)]
        if teacher.family == "pauli":
            near = fidelity(b, teacher.bank)
            out["nearest_mass"] = (np.bincount(near.argmax(axis=1), minlength=4)/size).tolist()
            out["nearest_infidelity"] = float(np.mean(1-near.max(axis=1)))
        panels.append(out)
    return panels
