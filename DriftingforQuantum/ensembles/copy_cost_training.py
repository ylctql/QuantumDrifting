"""Shot-only gradient observations for the stage-1 Bell-source comparisons."""
from collections import Counter

import numpy as np
import torch

from projected_circuit import Circuit
from projected_source import D, OPS, TRAIN, WORDS, meter
from copy_cost_source import BudgetEnd, Meter, score
from copy_cost_probe import first_step_probe
from torch.nn.utils import parameters_to_vector


def generator(seed, init):
    torch.manual_seed(seed)
    model = Circuit()
    if init == "structured":
        # Same trainable architecture. Encode a computational-basis label in
        # the first Ry layer using three tanh neurons at initialization.
        with torch.no_grad():
            first, last = model.angles[0], model.angles[2]
            last.weight.mul_(.12)
            last.bias.mul_(.12)
            first.weight[:3].zero_()
            first.bias[:3].zero_()
            for site in range(3):
                first.weight[site, 3+site] = 1
                last.weight[2*site, site] = np.pi/(2*np.tanh(1.))
                last.bias[2*site] += np.pi/2
    return model


@torch.no_grad()
def state_rows(model, angles):
    x = torch.zeros((len(angles), D), dtype=torch.complex64)
    x[:, 0] = 1
    x = model.local(x, angles[:, 0])*model.cz
    return model.local(x, angles[:, 1]).numpy()


def shifted_probes(model, angles, gates):
    shifted = angles.detach().clone()
    flat = shifted.view(D, -1)
    flat[np.arange(D), gates] += np.pi/2
    plus = state_rows(model, shifted)
    flat[np.arange(D), gates] -= np.pi
    return state_rows(model, angles.detach()), plus, state_rows(model, shifted)


class Backend:
    """Known statevectors implement Born sampling only; the optimizer receives bits."""
    def __init__(self, source, meter_obj, rng):
        self.source, self.meter, self.rng = source, meter_obj, rng

    def flips(self, positive, c, probe, wanted, op, gates, own, ticket):
        n = len(probe)
        if positive:
            upto = self.meter.quota(n, "inverse")
            prev = self.source.audit.starts - self.source.audit.counts["unmatched"]
            try:
                out = self.source.query(c, probe[:upto], wanted[:upto], op, gates, ticket[:upto])
            finally:
                used = self.source.audit.starts - self.source.audit.counts["unmatched"] - prev
                self.meter.add(used, "inverse")
        else:
            upto = self.meter.quota(n, "model", "inverse")
            labels = wanted[:upto].copy()
            mask = labels == -1
            labels[mask] = self.rng.integers(D, size=mask.sum())
            p = np.abs((probe[:upto].conj()*own[labels]).sum(1))**2
            out = labels, (self.rng.random(upto) < p).astype(float)
            self.meter.add(upto, "model", "inverse")
        if upto < n:
            raise BudgetEnd("model")
        return out

    def categorical(self, probes, basis, shots, control):
        # Measuring the reconstructed orthogonal basis costs one generator
        # preparation and one reconstructed-basis analyzer for every draw.
        n = len(probes)*shots
        used = self.meter.quota(n, "model", "inverse")
        if used != n:
            raise BudgetEnd("model")
        self.meter.add(used, "model", "inverse")
        self.meter.count["bank_analyzer"] += used
        self.meter.count[f"bank_control_{control}"] += used
        p = np.abs(probes @ basis.conj().T)**2
        return np.array([self.rng.multinomial(shots, row.astype(float)/row.sum(dtype=float)) for row in p])/shots

    def pauli(self, probes, op, shots):
        n = len(probes)*shots
        used = self.meter.quota(n, "model")
        if used != n:
            raise BudgetEnd("model")
        self.meter.add(used, "model")
        mean = np.einsum("bi,ij,bj->b", probes.conj(), op, probes).real
        return 2*self.rng.binomial(shots, np.clip((1+mean)/2, 0, 1))/shots-1


def kernel_side(hw, positive, c, probes, gates, lam, proposals, rule, stats):
    own, plus, minus = probes
    accepted = np.zeros(D, int)
    values = np.zeros(D)
    prefix = "pos" if positive else "neg"
    while True:
        sizes = np.maximum(proposals-accepted, 0) if rule == "fixed_accept" else np.full(D, proposals)
        ids = np.repeat(np.arange(D), sizes)
        labels = np.full(len(ids), -1, int)
        lengths = hw.rng.poisson(lam, len(ids))
        alive = np.ones(len(ids), bool)
        def flips(rows, states, op):
            # Record fresh and replay as separate queues to preserve the latent prior.
            result = np.empty(len(rows))
            fresh = labels[rows] < 0
            for mask in (fresh, ~fresh):
                at = rows[mask]
                if len(at):
                    tickets = np.column_stack((ids[at], at))
                    lab, bits = hw.flips(positive, c, states[ids[at]], labels[at], op,
                                         gates, own, tickets)
                    labels[at] = lab
                    result[mask] = bits
            return result

        for level in range(lengths.max(initial=0)):
            rows = np.flatnonzero(alive & (lengths > level))
            if not len(rows):
                break
            alive[rows] = flips(rows, own, "kernel").astype(bool)
        rows = np.flatnonzero(alive)
        pbit = flips(rows, plus, "shift+")
        mbit = flips(rows, minus, "shift-")
        values += np.bincount(ids[rows], weights=(pbit-mbit)/2, minlength=D)
        accepted += np.bincount(ids[rows], minlength=D)
        stats[prefix+"_proposals"] += len(ids)
        stats[prefix+"_accepted"] += len(rows)
        if rule != "fixed_accept" or np.all(accepted == proposals):
            break
    stats[prefix+"_empty"] += int((accepted == 0).sum())
    return lam*values/(proposals if rule == "mmd" else np.maximum(accepted, 1))


def observation(arm, cfg, hw, c, probes, gates, bank, stats):
    lam, count = cfg["lambda"], cfg["batch"]
    now, plus, minus = probes
    if arm in ("A", "B"):
        rule = "mmd" if arm == "B" else cfg["rule"]
        pos = kernel_side(hw, True, c, probes, gates, lam, count, rule, stats)
    elif arm in ("C", "label"):
        basis = bank[0][c]
        if arm == "C":
            p = hw.categorical(now, basis, count*2, c)
            weights = np.exp(lam*(p-1))
            weights /= weights.sum(1, keepdims=True)
        else:
            weights = np.eye(D)
        diff = (hw.categorical(plus, basis, count, c)-hw.categorical(minus, basis, count, c))/2
        pos = (weights*diff).sum(1)
        if arm == "label":
            return pos
        pos *= lam
    else:
        words = meter(TRAIN, False)[0]
        j = hw.rng.integers(len(words))
        op = OPS[WORDS.index(words[j])]
        a, b, v = [hw.pauli(now, op, count) for _ in range(3)]
        d = (hw.pauli(plus, op, count)-hw.pauli(minus, op, count))/2
        return 2*(bank[1][c, j]-(a*b).mean())*v*d
    neg_rule = "mmd" if arm == "B" else cfg["rule"]
    return pos-kernel_side(hw, False, c, probes, gates, lam, count, neg_rule, stats)


def train(job, cfg, conditions, validation, score_states, source, bank, setup, probe_data):
    seed, init, arm = job["seed"], job["init"], job["arm"]
    model = generator(seed, init)
    initial_weights = parameters_to_vector(model.parameters()).detach().clone()
    probe_result = None
    rng = np.random.default_rng([seed, 473])
    hw = Backend(source, Meter(setup["model_cap"]), np.random.default_rng([seed, 474]))
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    stats = Counter()
    checks = {}
    steps = 0
    def evaluate():
        with torch.no_grad():
            states = [model(x).numpy() for x in validation]
        return score(states, score_states)
    def snapshot():
        return dict(rmse=evaluate(), target=source.audit.starts if source else job["budget"],
                    model=hw.meter.count["model"], inverse=hw.meter.count["inverse"])
    checks["0"] = snapshot()
    reason = "steps"
    last_condition = -1
    for step in range(1, setup["steps"]+1):
        c = int(rng.integers(len(conditions)))
        last_condition = c
        gates = rng.integers(12, size=D)
        angles = model.parameters_for(conditions[c], model.noise)
        probes = shifted_probes(model, angles, gates)
        if source:
            source.audit.step = step
        try:
            slopes = observation(arm, cfg, hw, c, probes, gates, bank, stats)
        except BudgetEnd as exc:
            reason = str(exc)
            break
        # One uniformly selected gate angle per latent, then classical chain rule.
        loss = -(angles.reshape(D, 12)[np.arange(D), gates] *
                 torch.as_tensor(12*slopes, dtype=angles.dtype)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        opt.step()
        steps = step
        if step == 1:
            probe_result = first_step_probe(model,initial_weights,conditions[c],validation,probe_data,seed)
            probe_result["training_first_step"] = dict(target=source.audit.starts if source else job["budget"],
                                                       model=hw.meter.count["model"],inverse=hw.meter.count["inverse"])
        if steps in (8, 32, 128, setup["steps"]):
            checks[str(steps)] = snapshot()
    end = snapshot()
    result = dict(steps=steps, stop=reason, snapshots=checks, end=end,
                  model_bill=dict(hw.meter.count), candidate_bill=dict(stats),
                  last_condition=last_condition, paid_probe=probe_result)
    if source:
        result["target_bill"] = dict(source.audit.counts)
    return result

