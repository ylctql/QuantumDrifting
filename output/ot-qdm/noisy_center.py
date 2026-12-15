"""Conditional-expectation check. Scope and limits in check-plan.md."""
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment
from phase_check import P, THETA, EPS, STEP, diff, fidelity, teacher_potential, qdm

N, SEED, M, SHOTS = 8192, 241214, 8, 4


def sink(f, derivative, eps):
    # One directional derivative through 30 full row-column normalizations.
    plan = np.exp((f-1)/eps)
    change = None if derivative is None else plan*derivative/eps
    for _ in range(30):
        for axis in (2, 1):
            norm = plan.sum(axis=axis, keepdims=True)*M
            plan /= norm
            if change is not None:
                change = (change-plan*(M*change.sum(axis=axis, keepdims=True)))/norm
    if change is None:
        return (plan*(f-1)).sum((1, 2))
    return (plan*derivative+change*(f-1)).sum((1, 2))


def check():
    start = perf_counter()
    rng = np.random.default_rng(SEED)
    t = (rng.random((N, M)) >= P).astype(int)
    s = (rng.random((N, M)) >= P).astype(int)
    inputs = s[:, :, None], t[:, None, :]
    center = rng.binomial(SHOTS, fidelity(THETA)[inputs])/SHOTS
    shift = (fidelity(THETA+np.pi/2)-fidelity(THETA-np.pi/2))[inputs]/2
    hard = np.array([v[linear_sum_assignment(-f)].mean() for f, v in zip(center, shift)])
    columns = np.arange(N)[:, None], center.argmax(axis=1), np.arange(M)
    best = center[columns]
    cover = (.5*(best >= .05)*shift[columns]/np.maximum(.05, best)).mean(axis=1)
    values = {"OT / corrected OT": hard, "OT+cov": hard+cover}
    worst = 0.
    for i, eps in enumerate([EPS, 1.0]):
        vals = []
        for j in range(0, N, 512):
            if sys.stdout.isatty():
                done = i*N+j
                elapsed = perf_counter()-start
                rate = (" ETA %.1fs" % ((2*N-done)*elapsed/done)) if done >= 1024 else ""
                print(f"\rSinkhorn  {done}/{2*N}  {elapsed:.1f}s{rate}   ", end="", flush=True)
            f, v = center[j:j+512], shift[j:j+512]
            vals.append(sink(f, v, eps))
            if j == 0:
                fd = (sink(f[:10]+STEP*v[:10], None, eps)-sink(f[:10]-STEP*v[:10], None, eps))/(2*STEP)
                worst = max(worst, float(np.max(abs(fd-vals[-1][:10]))))
                assert worst < 1e-7, worst
        label = f"Sinkhorn eps={eps}"
        values[label] = np.concatenate(vals)
        if eps == EPS:
            values[label+" +cov"] = values[label]+cover
    result = dict(tables=N, seed=SEED, batch=M, shots=SHOTS, p=P, degrees=np.degrees(THETA),
                  max_fd_error=worst, ideal_QDM=qdm(THETA),
                  ideal_MMD=diff(lambda z: teacher_potential(z, norm=False)),
                  noisy_center={k: dict(mean=float(v.mean()), se=float(v.std(ddof=1)/np.sqrt(N)))
                                for k, v in values.items()})
    data = json.dumps(result, indent=2)
    Path(__file__).with_name("noisy-center.json").write_text(data+"\n", encoding="utf-8")
    print(f"\rSinkhorn  {2*N}/{2*N}  {perf_counter()-start:.1f}s  complete        ")
    print(data)


if __name__ == "__main__":
    try:
        check()
    except BaseException:
        print("\nDirection check stopped.")
        raise
