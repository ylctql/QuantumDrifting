"""BELL-002. Matched finite-shot first Adam steps on the eight archived Bell sources."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

from bell_shot_sweep import (ARM_TYPE, D, INITS, METHODS, ROOT, SEEDS, SPLIT, STEPS,
                             Progress, config, controls, generator, np, probabilities,
                             read, refpath, save, shifted_probes, torch)
from filelock import FileLock
from projected_source import features, OPS, WORDS

LOW, HIGH = 12, 3072
REPS = (8192, 2048, 2048, 2048)
CHUNK = 128
PAULI = torch.tensor(OPS[WORDS.index("ZXZ")], dtype=torch.complex128)
CARD = ROOT.parent / "research" / "cards" / "BELL-002.md"


def result_folder():
    sources = [Path(__file__), CARD] + [ROOT / f"{f}.py" for f in (
        "bell_shot_sweep", "bell_exact_update", "copy_cost_training", "copy_cost_source",
        "copy_cost_stage1", "projected_source", "projected_circuit")]
    h = hashlib.sha256()
    for path in sources:
        h.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return ROOT / "results" / ("bell-one-step-dev-" + h.hexdigest()[:12])


def schedule(seed):
    rng = np.random.default_rng([seed, 473])
    prefix, h = [], hashlib.sha256()
    for step in range(STEPS):
        control, gates = int(rng.integers(SPLIT)), rng.integers(12, size=D)
        h.update(bytes([control, *gates]))
        if step < len(REPS):
            prefix.append((control, gates))
    return prefix, h.hexdigest()


def marginal_law(probs, lam):
    base, plus, minus = probs
    k = np.exp(lam * (base - 1))
    pos = (k * plus * (1 - minus)).mean(1)
    neg = (k * minus * (1 - plus)).mean(1)
    accept = k.mean(1)
    categories = np.stack([1-accept, pos, neg, accept-pos-neg], axis=-1)
    np.testing.assert_allclose(categories.sum(1), 1., atol=1e-14)
    assert np.min(categories) >= -1e-14
    # E[number of unshifted Poisson tests until first failure] + two shifted tests per acceptance.
    gap = 1-base
    tests = np.divide(-np.expm1(-lam*gap), gap, out=np.full_like(gap, lam), where=gap != 0)
    return np.maximum(categories, 0.), float((tests + 2*k).mean(1).sum())


def sample_counts(rng, law, count, batch):
    return np.stack([rng.multinomial(batch, row, size=count) for row in law], axis=1)


def slope(counts, batch, method, lam):
    denom = np.maximum(batch - counts[:, :, 0], 1) if method == "drift" else batch
    return lam * (counts[:, :, 1] - counts[:, :, 2]) / (2 * denom)


class FirstStep:
    """One independent native Adam state per replica of exactly the same starting network."""
    def __init__(self, model, cond, gates, lr):
        self.model, self.cond, self.gates, self.lr = model, cond, gates, lr
        self.params = dict(model.named_parameters())
        self.selected = model.parameters_for(cond, model.noise).reshape(D,12)[np.arange(D), gates]

    def run(self, slopes):
        weights = torch.as_tensor(-12*slopes, dtype=self.selected.dtype) / D
        grads = torch.autograd.grad(self.selected, tuple(self.params.values()), weights,
                                    is_grads_batched=True, retain_graph=True)
        # Same scaling as clip_grad_norm_(..., 5), independently for every network.
        norms = torch.stack([g.flatten(1).norm(dim=1) for g in grads], dim=1).norm(dim=1)
        if not torch.isfinite(norms).all():
            raise FloatingPointError("nonfinite gradient")
        scale = torch.clamp(5/(norms+1e-6), max=1.)
        batch_params = {}
        for (name, p), g in zip(self.params.items(), grads):
            current = torch.nn.Parameter(p.detach().expand(len(weights), *p.shape).contiguous().clone())
            current.grad = g * scale.view(-1, *([1] * p.ndim))
            batch_params[name] = current
        opt = torch.optim.Adam(batch_params.values(), lr=self.lr, foreach=False)
        opt.step()
        with torch.no_grad():
            def states(params):
                return torch.func.functional_call(self.model, params, (self.cond, self.model.noise))
            psi = torch.vmap(states)(batch_params).to(torch.complex128)
            values = ((psi @ PAULI.T) * psi.conj()).sum(-1).real
            return values.square().mean(-1).numpy(), batch_params

    def check(self, slopes, batch_q, batch_params):
        ref = copy.deepcopy(self.model)
        opt = torch.optim.Adam(ref.parameters(), lr=self.lr)
        selected = ref.parameters_for(self.cond, ref.noise).reshape(D,12)[np.arange(D),self.gates]
        loss = -(selected * torch.as_tensor(12*slopes, dtype=selected.dtype)).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ref.parameters(), 5., error_if_nonfinite=True)
        opt.step()
        max_error = max(float((p.detach()-batch_params[n][0].detach()).abs().max())
                        for n,p in ref.named_parameters())
        with torch.no_grad():
            q = np.mean(features(ref(self.cond).numpy(), ("ZXZ",))**2)
        np.testing.assert_allclose(batch_q, q, atol=2e-6, rtol=0)
        if max_error > 2e-5:
            raise AssertionError(f"batched/scalar Adam parameter mismatch {max_error}")
        return dict(max_parameter_error=max_error, readout_error=abs(float(q)-batch_q))


def run_cell(seed, init, index, tick):
    schedule_rows, schedule_hash = schedule(seed)
    c, gates = schedule_rows[index]
    conditions, truth = controls(seed, SPLIT//2)
    model = generator(seed, init)
    vec = torch.nn.utils.parameters_to_vector(model.parameters()).detach().numpy()
    init_hash = hashlib.sha256(vec.tobytes()).hexdigest()
    archive = read(refpath(seed, init, "drift", "exact"))
    assert (init_hash, schedule_hash) == (archive["initial_hash"], archive["schedule_hash"])
    cfg = config(ARM_TYPE["drift"], "L1", False)
    lam, lr = cfg["lambda"], cfg["lr"]
    other = config(ARM_TYPE["mmd"], "L1", False)
    assert (lam, lr) == (other["lambda"], other["lr"])
    step = FirstStep(model, conditions[c], gates, lr)
    probes = shifted_probes(model, model.parameters_for(conditions[c], model.noise), gates)
    pos, target_cost = marginal_law(probabilities(probes, truth[c]), lam)
    neg, model_cost = marginal_law(probabilities(probes, probes[0]), lam)
    tau = float(np.mean(features(truth[c], ("ZXZ",))**2))
    q0 = float(np.mean(features(probes[0], ("ZXZ",))**2))
    n = REPS[index]
    rng = np.random.default_rng([seed, 260207, INITS.index(init), index])
    losses = {m: np.zeros((n,2)) for m in METHODS}
    audits = {}
    for start in range(0, n, CHUNK):
        size = min(n-start, CHUNK)
        pl, nl = sample_counts(rng,pos,size,LOW), sample_counts(rng,neg,size,LOW)
        ph = pl + sample_counts(rng,pos,size,HIGH-LOW)
        nh = nl + sample_counts(rng,neg,size,HIGH-LOW)
        for method in METHODS:
            for i,(batch,p,m) in enumerate(((LOW,pl,nl),(HIGH,ph,nh))):
                slopes = slope(p,batch,method,lam) - slope(m,batch,method,lam)
                q, params = step.run(slopes)
                if start == 0:
                    audits[f"{method}_{batch}"] = step.check(slopes[0],q[0],params)
                losses[method][start:start+size,i] = (q-tau)**2
        tick((start+size)/n)
    metrics = {}
    for method, loss in losses.items():
        delta = loss[:,0] - loss[:,1]
        metrics[method] = dict(low=loss[:,0].mean(), high=loss[:,1].mean(),
                               delta=delta.mean(), se=delta.std(ddof=1)/np.sqrt(n),
                               half_means=loss.reshape(2,-1,2).mean(1).tolist())
    return dict(seed=seed, init=init, schedule=index, control=c, gates=gates.tolist(), n=n,
                initial_hash=init_hash, schedule_hash=schedule_hash, parameters=int(vec.size),
                tau=tau, q0=q0, lr=lr, lam=lam, metrics=metrics, audits=audits,
                expected_calls_per_unit_B=dict(target=target_cost, model=model_cost,
                                               inverse=target_cost+model_cost))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", action="store_true", help="print the signed result path and exit")
    args = parser.parse_args()
    folder = result_folder()
    if args.path:
        print(folder.relative_to(ROOT.parent).as_posix())
        return
    torch.set_num_threads(1)
    folder.mkdir(parents=True,exist_ok=True)
    jobs = {(s,i,k):folder/f"{s}-{i}-{k}.json"
            for k in range(len(REPS)) for s in SEEDS for i in INITS}
    with FileLock(folder/"run.lock", timeout=0):
        pending = [(key,path) for key,path in jobs.items() if not path.exists()]
        progress = Progress(len(jobs)-len(pending), len(jobs))
        try:
            for (s,i,k),path in pending:
                label = f"schedule {k+1}/4 {s} {i}"
                progress.show(label)
                cell = run_cell(s,i,k,lambda f: progress.show(label,f))
                save(path,cell)
                progress.done += 1
        except BaseException as exc:
            progress.show(f"stopped: {type(exc).__name__}", final=True)
            raise
        progress.show("complete", final=True)
    print(folder.relative_to(ROOT.parent).as_posix())


if __name__ == "__main__":
    main()
