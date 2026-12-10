"""Pure-state targets and independent physics scores for the paired benchmark."""
import numpy as np
from scipy.linalg import hadamard
from scipy.stats import wasserstein_distance

from data import reconstruct
from evaluation import chord, offdiag


DEPTH, MONITOR_RATE = 6, .30
TRAIN, HOLDOUT = 96, 512
COPIES = {"trajectory": 2048, "graph_measured": 1024}


def stream(seed, tag):
    return np.random.default_rng(np.random.SeedSequence([seed, tag]))


def circuit(seed):
    rng = stream(seed, 1)
    layers = []
    for level in range(DEPTH):
        gates = []
        for site in range(level % 2, 5, 2):
            z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
            q, r = np.linalg.qr(z)
            gates.append((site, q * (r.diagonal() / np.abs(r.diagonal()))))
        layers.append(gates)
    return layers


def trajectories(layers, rng, count, measured):
    """Same gates for both unravelings. Keep every Born outcome."""
    states = np.zeros((count, 64), dtype=np.complex128)
    states[:, 0] = 1
    bits = (np.arange(64)[:, None] >> np.arange(5, -1, -1)) & 1
    for gates in layers:
        for site, gate in gates:
            block = states.reshape(count, 2**site, 4, 2**(4-site))
            states = np.einsum("ij,bajc->baic", gate, block).reshape(count, 64)
        for site in range(6):
            one = bits[:, site].astype(bool)
            if measured:
                ids = np.flatnonzero(rng.random(count) < MONITOR_RATE)
                prob_one = (np.abs(states[ids][:, one])**2).sum(axis=1)
                outcomes = rng.random(len(ids)) < prob_one
                collapsed = states[ids] * (outcomes[:, None] == one)
                states[ids] = collapsed / np.linalg.norm(collapsed, axis=1, keepdims=True)
            else:
                flips = rng.random(count) < MONITOR_RATE / 2
                states[np.ix_(flips, one)] *= -1
    return states


def entropy(states):
    block = states.reshape(-1, 8, 8)
    rho = block @ block.conj().transpose(0, 2, 1)
    return -np.log2(np.clip((np.abs(rho)**2).sum(axis=(1, 2)), 1/8, 1))


def graph_basis():
    bits = (np.arange(32)[:, None] >> np.arange(5)) & 1
    edges = (bits * np.roll(bits, 1, axis=1)).sum(axis=1)
    return (hadamard(32) * (-1)**edges / np.sqrt(32)).astype(np.complex128)


def training_data(task, seed):
    if task == "trajectory":
        layers = circuit(seed)
        clean = trajectories(layers, stream(seed, 2), TRAIN, True)
        test = trajectories(layers, stream(seed, 3), HOLDOUT, True)
        wrong = trajectories(layers, stream(seed, 4), HOLDOUT, False)
        replicate = trajectories(layers, stream(seed, 5), HOLDOUT, True)
        ref = dict(test=test, test_self=offdiag(chord(test, test)), ent=entropy(test), wrong_ent=entropy(wrong))
        checks = dict(target_repeat_w1=wasserstein_distance(ref["ent"], entropy(replicate)),
                      wrong_target_w1=wasserstein_distance(ref["ent"], ref["wrong_ent"]))
    else:
        test = graph_basis()
        ref = dict(test=test)
        if task == "graph_exact":
            return test, ref, {}
        clean = np.repeat(test, TRAIN // len(test), axis=0)
        checks = {}
    train = reconstruct(stream(seed, 6), clean, COPIES[task])
    checks["reconstruction_fidelity"] = float(np.mean(np.abs((train.conj() * clean).sum(axis=1))**2))
    return train, ref, checks


def scores(task, generated, ref):
    x = np.asarray(generated, dtype=np.complex128)
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    test = ref["test"]
    if task == "trajectory":
        s = entropy(x)
        w1 = wasserstein_distance(ref["ent"], s)
        return dict(entropy_w1=w1, energy=2*chord(x, test).mean()-offdiag(chord(x, x))-ref["test_self"],
                    wrong_minus_target_w1=wasserstein_distance(ref["wrong_ent"], s)-w1)
    fidelity = np.abs(x @ test.conj().T)**2
    best = fidelity.max(axis=1)
    ids = fidelity.argmax(axis=1)[best >= .8]
    mass = np.bincount(ids, minlength=32) / len(x)
    # Rejected particles are a 33rd bin; an uninformative tie scores TV=1.
    return dict(mode_tv=(np.abs(mass-1/32).sum() + 1-mass.sum()) / 2,
                modes_found=int(np.count_nonzero(mass)), mean_best_fidelity=float(best.mean()),
                energy=2*chord(x, test).mean()-chord(x, x).mean()-31/32)
