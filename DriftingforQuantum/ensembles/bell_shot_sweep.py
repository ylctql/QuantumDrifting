"""Per-update shot sweep for the paired Bell-source drift and MMD experiment."""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
from itertools import product
import json
import os
import sys
import time

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.special import gammainc
from scipy.stats import binom
import torch
from filelock import FileLock, Timeout
from threadpoolctl import threadpool_limits

from bell_exact_update import (ARM_TYPE, CHECKPOINTS, INITS, MARGIN, ROOT, SEEDS, SPLIT, STEPS,
                               read, snapshot)
from benchmark import measure_peak, save
from copy_cost_source import Audit, Meter, Source, controls
from copy_cost_stage1 import config
from copy_cost_training import Backend, generator, kernel_side, shifted_probes
from projected_source import D
from unravel_console import Progress


REFERENCE = ROOT / "results" / "bell-exact-dev-e624163b34e2"
METHODS = ("drift", "mmd")
DOSES = (12, 48, 192, 768, 3072)
REPEATS = (0, 1)
PILOT_STEPS = 32
FINAL = str(STEPS)


@lru_cache(None)
def continues(level, lam):
    # P(K >= level+1 | K >= level) for the Poisson kernel test count.
    survival = 1. if level == 0 else gammainc(level, lam)
    return float(gammainc(level+1, lam) / survival)


def probabilities(probes, support):
    return [np.clip(abs(x.astype(np.complex128) @ support.conj().T)**2, 0, 1) for x in probes]


def sample_side(rng, probs, batch, lam, method):
    base, plus, minus = probs
    pending = rng.multinomial(batch, np.full(D, 1/D), size=D)
    accepted = np.zeros_like(pending)
    tests = level = 0
    while pending.any():
        tested = rng.binomial(pending, continues(level, lam))
        accepted += pending - tested
        tests += int(tested.sum())
        pending = rng.binomial(tested, base)
        level += 1
    kept = accepted.sum(axis=1)
    shifted = (rng.binomial(accepted, plus) - rng.binomial(accepted, minus)).sum(axis=1) / 2
    denominator = np.maximum(kept, 1) if method == "drift" else batch
    used = tests + 2*int(kept.sum())
    return lam*shifted/denominator, used, int(kept.sum()), int((kept == 0).sum())


def check_sampler():
    """Audit the joint law of accepted candidates, shifted observations and physical costs."""
    cond, target = controls(71993, 12)
    model = generator(71993, "structured")
    gates = np.arange(D)
    probes = shifted_probes(model, model.parameters_for(cond[0], model.noise), gates)
    for i, (positive, method, batch) in enumerate(((True, "drift", 12), (False, "mmd", 48),
                                                   (True, "drift", 3072))):
        hw = Backend(Source(target, "addressed", np.random.default_rng(140+i), Audit(None), sys.maxsize),
                     Meter(sys.maxsize), np.random.default_rng(230+i))
        support = target[0] if positive else probes[0]
        probs = probabilities(probes, support)
        rng = np.random.default_rng(781+i)
        # Include second raw moments to catch inadvertent changes in shot variance.
        grouped, original = [], []
        for _ in range(256 if batch < 3072 else 48):
            y, cost, kept, empty = sample_side(rng, probs, batch, 1., method)
            grouped.append(np.r_[y, y*y, cost, kept, empty])
            old = hw.meter.count["inverse"]
            stats = Counter()
            y = kernel_side(hw, positive, 0, probes, gates, 1., batch,
                            "ratio" if method == "drift" else "mmd", stats)
            prefix = "pos" if positive else "neg"
            original.append(np.r_[y, y*y, hw.meter.count["inverse"]-old,
                                  stats[prefix+"_accepted"], stats[prefix+"_empty"]])
        a, b = np.array(grouped), np.array(original)
        se = np.sqrt((a.var(axis=0, ddof=1)+b.var(axis=0, ddof=1))/len(a))
        if np.any(abs(a.mean(0)-b.mean(0)) > 6*se + 1e-8):
            raise RuntimeError("Grouped sampler disagrees with original shot code")
        f, plus, minus = probs
        k = np.exp(f-1)
        rate = k.mean(1)
        first = (k*(plus-minus)/2).mean(1)
        second = (k*(plus+minus-2*plus*minus)/4).mean(1)
        expected = first
        variance = (second-first**2)/batch
        if method == "drift":
            nonempty = 1-(1-rate)**batch
            accepted_mean = first/rate
            n = np.arange(1, batch+1)[:, None]
            inv_count = (binom.pmf(n, batch, rate)/n).sum(0)
            expected = nonempty*accepted_mean
            variance = ((second/rate-accepted_mean**2)*inv_count
                        + nonempty*(1-nonempty)*accepted_mean**2)
        # Analytic SE also covers rare flips which may never occur in a short check.
        expected_se = np.sqrt(np.maximum(variance, 0)/len(a))
        np.testing.assert_array_less(abs(a[:, :D].mean(0)-expected), 6*expected_se + 1e-8)


def refpath(seed, init, method, suffix):
    return REFERENCE / f"{seed}-{init}-{method}_{suffix}.json"


def fit(job, steps, progress):
    seed, init, method, batch, rep = job
    start = time.perf_counter()
    cfg = config(ARM_TYPE[method], "L1", False)
    lam = cfg["lambda"]
    conditions, truth = controls(seed, SPLIT//2)
    schedule = np.random.default_rng([seed, 473])
    rng = np.random.default_rng([seed, 25191, batch, rep])
    model = generator(seed, init)
    init_hash = hashlib.sha256(torch.nn.utils.parameters_to_vector(
        model.parameters()).detach().numpy().tobytes()).hexdigest()
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    plan = hashlib.sha256()
    bill = Counter()
    snaps = {0: snapshot(model, conditions, truth, lam)}
    loop_start = time.perf_counter()
    scoring_seconds = 0.
    for step in range(1, steps+1):
        c = int(schedule.integers(SPLIT))
        gates = schedule.integers(12, size=D)
        plan.update(bytes([c, *gates]))
        angles = model.parameters_for(conditions[c], model.noise)
        probes = shifted_probes(model, angles, gates)
        pos, target, kept_p, empty_p = sample_side(rng, probabilities(probes, truth[c]), batch, lam, method)
        neg, generated, kept_n, empty_n = sample_side(rng, probabilities(probes, probes[0]), batch, lam, method)
        bill.update(dict(target=target, model=generated, pos_kept=kept_p, neg_kept=kept_n,
                         pos_empty=empty_p, neg_empty=empty_n))
        loss = -(angles.reshape(D, 12)[np.arange(D), gates] *
                 torch.as_tensor(12*(pos-neg), dtype=angles.dtype)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        opt.step()
        if step in CHECKPOINTS or step == steps:
            before_score = time.perf_counter()
            snaps[step] = snapshot(model, conditions, truth, lam)
            scoring_seconds += time.perf_counter()-before_score
        if step % 8 == 0 or step == steps:
            progress(step)
    loop_seconds = time.perf_counter()-loop_start
    anchor = read(refpath(seed, init, method, "exact"))
    reference_hash = anchor["schedule_hash"] if steps == STEPS else plan.hexdigest()
    if init_hash != anchor["initial_hash"] or plan.hexdigest() != reference_hash:
        raise ValueError("Unpaired initialization or training schedule")
    np.testing.assert_allclose(snaps[0]["rmse"], anchor["snapshots"]["0"]["rmse"], atol=1e-7, rtol=0)
    return dict(seed=seed, init=init, method=method, batch=batch, rep=rep, steps=steps,
                source="new", snapshots=snaps, initial_hash=init_hash, schedule_hash=plan.hexdigest(),
                target=bill["target"], model=bill["model"], inverse=bill["target"]+bill["model"],
                pos_kept=bill["pos_kept"], neg_kept=bill["neg_kept"], pos_empty=bill["pos_empty"],
                neg_empty=bill["neg_empty"], seconds=time.perf_counter()-start, loop_seconds=loop_seconds,
                scoring_seconds=scoring_seconds, peak_mib=measure_peak())


def archived(seed, init, method, exact):
    old = read(refpath(seed, init, method, "exact" if exact else "shot"))
    cand = old["candidates"]
    if (old["steps"] != STEPS or (not exact and
            any(cand[k] != D*DOSES[0]*STEPS for k in ("pos_proposals", "neg_proposals")))):
        raise ValueError("Unexpected archived reference")
    return dict(seed=seed, init=init, method=method, batch=0 if exact else DOSES[0], rep=0,
                steps=old["steps"], snapshots=old["snapshots"], initial_hash=old["initial_hash"],
                schedule_hash=old["schedule_hash"], source="archive", target=old["target_starts"],
                model=old["model_bill"].get("model", 0), inverse=old["model_bill"].get("inverse", 0),
                pos_kept=cand.get("pos_accepted"), neg_kept=cand.get("neg_accepted"),
                pos_empty=cand.get("pos_empty"), neg_empty=cand.get("neg_empty"),
                seconds=old["seconds"], peak_mib=old["peak_mib"])


def jobs(pilot):
    if pilot:
        return list(product(SEEDS[:1], INITS, METHODS, DOSES, (1,)))
    return [job for job in product(SEEDS, INITS, METHODS, DOSES, REPEATS)
            if job[3:] != (DOSES[0], 0)]


def timing(folder, rows):
    counts = Counter((m,b) for _,_,m,b,_ in jobs(False))
    predicted = Counter()
    for (m,b), n in counts.items():
        cell = [r for r in rows if (r["method"],r["batch"]) == (m,b)]
        for key in ("target", "model", "inverse"):
            predicted[key] += n*STEPS*np.mean([r[key]/r["steps"] for r in cell])
        # Audit only five post-update checkpoints in a full trajectory. Do not
        # extrapolate the much higher checkpoint frequency of a 32-step pilot.
        predicted["loop_seconds"] += n*np.mean([
            (r["loop_seconds"]-r["scoring_seconds"])*STEPS/r["steps"] +
            r["scoring_seconds"]*(len(CHECKPOINTS)-1)/(len(r["snapshots"])-1) for r in cell])
    setup = [r["seconds"]-r["loop_seconds"] for r in rows]
    data = dict(full_fits=sum(counts.values()), projected_seconds=predicted["loop_seconds"] +
                max(setup) + sum(counts.values())*np.median(setup), peak_mib=max(r["peak_mib"] for r in rows),
                projected_new_target=round(predicted["target"]), projected_new_model=round(predicted["model"]),
                projected_new_inverse=round(predicted["inverse"]))
    save(folder/"timing.json", data)
    return data


def main():
    from bell_shot_analysis import summarize
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("pilot","run"), default="run")
    pilot = parser.parse_args().mode == "pilot"
    torch.set_num_threads(1)
    inputs = ("bell_shot_sweep.py", "bell_shot_analysis.py", "bell_exact_update.py", "copy_cost_source.py",
              "copy_cost_training.py", "copy_cost_stage1.py", "projected_source.py", "projected_circuit.py", "data.py")
    digest = hashlib.sha256(str((sys.version, torch.__version__, np.__version__)).encode())
    for path in [*(ROOT/k for k in inputs), *(refpath(*key) for key in product(
            SEEDS, INITS, METHODS, ("shot","exact")))]:
        digest.update(path.read_bytes())
    folder = ROOT/"results"/f"bell-shots-{'pilot' if pilot else 'dev'}-{digest.hexdigest()[:12]}"
    folder.mkdir(parents=True, exist_ok=True)
    work = jobs(pilot)
    steps = PILOT_STEPS if pilot else STEPS
    with FileLock(str(folder/"active.lock"), timeout=0), threadpool_limits(1):
        paths = [folder/("{}-{}-{}-{}-{}.json".format(*j)) for j in work]
        done = sum(p.is_file() for p in paths)
        bar = Progress(done, len(work))
        try:
            bar.show("checking shot sampler")
            check_sampler()
            for job, path in zip(work, paths):
                if path.is_file():
                    continue
                seed, init, method, batch, rep = job
                def update(step):
                    bar.show(f"{seed} {init} {method} B{batch} R{rep} {step}/{steps}", step/steps)
                record = fit(job, steps, update)
                save(path, record)
                done += 1
                bar.done = done
            rows = [read(path) for path in paths]
            if pilot:
                result = timing(folder, rows)
            else:
                for key in product(SEEDS, INITS, METHODS, (False, True)):
                    rows.append(archived(*key))
                result = summarize(folder, rows, SEEDS, INITS, METHODS, DOSES, REPEATS, STEPS, MARGIN)
            bar.show("complete", final=True)
        except BaseException:
            bar.show("interrupted/failed", final=True)
            raise
    print(folder, flush=True)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Timeout:
        sys.exit("This result directory is already in use.")
    except KeyboardInterrupt:
        sys.exit(130)
