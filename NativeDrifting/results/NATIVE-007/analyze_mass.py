"""Post-hoc fixed-support diagnostics on the original confirm instances, without refitting the protocol."""
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

for lib in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[lib] = "1"

import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "research"))
from external_mass_study import SPEC, STARTS, TASKS, VARIANTS, io, read_receipt
from branch_mass import update_mass
from external_ensembles import initial, ot, source

SIGNATURE = "d05127854a6acd2088435346811618b338c33877ff2aa21473f8ffb95877f8bd"
RUN = ROOT / "runs/NATIVE-007" / SIGNATURE[:16]


def minimize_mmd(gram, target, uniform):
    def objective(q):
        g = gram @ q
        return (.5 * g - target) @ q, g - target

    fit = minimize(objective, uniform, jac=True, method="SLSQP", bounds=[(0, 1)] * len(uniform),
                   constraints=[{"type": "eq", "fun": lambda q: q.sum() - 1,
                                 "jac": lambda q: np.ones_like(q)}],
                   options={"ftol": 1e-13, "maxiter": 300})
    if not fit.success:
        raise ValueError(fit.message)
    q = fit.x.clip(0, 1)
    q /= q.sum()
    grad = gram @ q - target
    if q @ grad - grad.min() > 1e-6:
        raise ValueError("Simplex optimum failed the first-order bound")
    return q


def measure(states, pool, ref, case, config):
    k = len(states)
    q0 = np.full(k, 1 / k)
    f_pool = np.clip(abs(states.conj() @ pool.T) ** 2, 0, 1)
    f_ref = np.clip(abs(states.conj() @ ref.T) ** 2, 0, 1)
    f_self = np.clip(abs(states.conj() @ states.T) ** 2, 0, 1)
    target = np.exp(config["bandwidth"] * (f_pool - 1)).mean(axis=1)
    gram = np.exp(config["bandwidth"] * (f_self - 1))
    witness = target - gram @ q0
    final = case["arms"]["mass"]["curve"][-1]
    initial_ot = ot(states, q0, ref)
    np.testing.assert_allclose(initial_ot, case["initial"]["ot"], atol=1e-8, rtol=0)
    fixed_floor = (1 - f_ref.max(axis=0)).mean()
    # Unconstrained OT weights are the proportions assigned to nearest states.
    # Weights selected on the training pool can legitimately be evaluated on ref.
    q_train_ot = np.bincount(f_pool.argmax(axis=0), minlength=k) / len(pool)
    q_exact = q0.copy()
    for step in range(final["step"]):
        rate = config["mass_rate"] / (1 + step / 12) ** .65
        q_exact = update_mass(q_exact, target - gram @ q_exact, rate)
    mmd_q = minimize_mmd(gram, target, q0)
    final_ot = final["scores"]["ot"]
    result = dict(initial=initial_ot, observed=final_ot, gain=initial_ot-final_ot,
                  floor=fixed_floor, headroom=initial_ot-fixed_floor,
                  train_ot=ot(states, q_train_ot, ref), mean_readout=ot(states, q_exact, ref),
                  min_train_mmd=ot(states, mmd_q, ref), witness_range=np.ptp(witness),
                  max_weight_mmd=mmd_q.max(), max_weight_train_ot=q_train_ot.max(),
                  change_weight_mmd=.5 * abs(mmd_q-q0).sum())
    if min(result[key] for key in ("observed", "train_ot", "mean_readout", "min_train_mmd",
                                   "initial")) < fixed_floor - 1e-8:
        raise ValueError("A score violated the fixed-support lower bound")
    return result


def diagnose(config, task, index):
    stage = "confirm"
    cases = read_receipt(RUN / stage / f"{task}-{index:04}.json", (stage, task, index),
                         SIGNATURE, config)["body"]["cases"]
    # Identical independent streams and initial states to external_mass_cell.evaluate.
    seeds = np.random.SeedSequence([7102026, 1, TASKS.index(task), index])
    for variant, child in zip(VARIANTS, seeds.spawn(len(VARIANTS))):
        world, data, hold, _, init, _, _ = child.spawn(7)
        draw, _, _ = source(task, variant, stage, np.random.default_rng(world))
        pool = draw(np.random.default_rng(data), config["train_events"], False)
        ref = draw(np.random.default_rng(hold), config["score_events"], True)
        for setting in STARTS:
            states = initial(task, setting, config["tasks"][task]["tickets"], pool.shape[1],
                             np.random.default_rng(init))[:, :, 0]
            key = f"{variant}-{setting}"
            yield key, measure(states, pool, ref, cases[key], config)


def main():
    config = io.read(ROOT / SPEC)
    counts = {k: v["n"] for k, v in io.read(RUN / "comparison.json")["tasks"].items()}
    total = sum(counts.values())
    output = defaultdict(dict)
    start = last = time.monotonic()
    done = 0
    terminal = sys.stderr.isatty()
    try:
        for task in TASKS:
            rows = defaultdict(list)
            for index in range(counts[task]):
                for key, row in diagnose(config, task, index):
                    rows[key].append(row)
                done += 1
                now = time.monotonic()
                if done in (1, total) or now - last >= (1 if terminal else 20):
                    elapsed = now - start
                    print(f"重放 {task} {done}/{total}  已用 {elapsed:.0f}s  "
                          f"预计剩余 {elapsed * (total-done)/done:.0f}s",
                          file=sys.stderr, end="     \r" if terminal else "\n", flush=True)
                    last = now
            for key, sample in rows.items():
                gains = [s["gain"] for s in sample]
                output[task][key] = dict(n=len(sample),
                    means={metric: float(np.mean([s[metric] for s in sample])) for metric in sample[0]},
                    gain_quartiles=np.quantile(gains, [.25, .5, .75]).tolist(),
                    gain_over_001=sum(float(x) > config["margin"] for x in gains))
        dest = HERE / "mass-diagnostics.json"
        dest.write_text(json.dumps(dict(signature=SIGNATURE, tasks=output), indent=2) + "\n",
                        encoding="utf-8")
    except BaseException:
        print(f"重放中止 {done}/{total}  {time.monotonic()-start:.1f}s", file=sys.stderr)
        raise
    print(f"重放完成 {done}/{total}  {time.monotonic()-start:.1f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
