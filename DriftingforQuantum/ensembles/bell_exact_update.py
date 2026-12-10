"""Paired conditional-oracle control for the stage-1 Bell update estimator."""
import argparse
from collections import Counter
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import sys
import time

for name in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import torch
from filelock import FileLock, Timeout
from threadpoolctl import threadpool_limits

from benchmark import measure_peak, save
from copy_cost_source import Audit, Meter, Source, controls, score
from copy_cost_stage1 import config
from copy_cost_training import Backend, generator, observation, shifted_probes
from evaluation import write_csv
from projected_source import D
from unravel_console import Progress


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "results" / "copy-stage1-dev-8856db2c322a"
SEEDS = tuple(range(48201, 48209))
INITS = ("random", "structured")
ARMS = ("drift_shot", "drift_mean", "drift_exact", "mmd_shot", "mmd_exact",
        "label_shot", "label_mean")
STEPS, PILOT_STEPS, SPLIT = 832, 128, 24
CHECKPOINTS = (0, 8, 32, 128, 416, STEPS)
MARGIN = .01
ARM_TYPE = {"drift": "A", "mmd": "B", "label": "label"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def bank_path(seed):
    return ARCHIVE / f"bank-{seed}-addressed-1048576.npz"


def exact_side(probes, support, lam, batch):
    # Frozen support includes all eight labels, including self on the model side.
    overlaps = [abs(x.astype(np.complex128) @ support.conj().T)**2 for x in probes]
    base, plus, minus = overlaps
    weights = np.exp(lam * (np.clip(base, 0, 1) - 1))
    rate = weights.mean(axis=1)
    shifted = (np.clip(plus, 0, 1) - np.clip(minus, 0, 1)) / 2
    mmd = lam * (weights * shifted).mean(axis=1)
    ratio = mmd / rate
    nonempty = 1 - (1 - rate)**batch
    return ratio, nonempty * ratio, mmd


def fields(probes, support, cfg):
    args = cfg["lambda"], cfg["batch"]
    positive = exact_side(probes, support, *args)
    negative = exact_side(probes, probes[0], *args)
    return dict(zip(("drift_exact", "drift_mean", "mmd_exact"),
                    (pos-neg for pos, neg in zip(positive, negative))))


def label_mean(probes, basis):
    distributions = []
    for x in probes[1:]:
        overlaps = abs(x @ basis.conj().T)**2
        distributions.append(np.diag(overlaps / overlaps.sum(axis=1, keepdims=True)))
    return (distributions[0] - distributions[1]) / 2


def kernel_error(samples, truth, lam):
    def kernel(a, b):
        f = abs(a @ b.conj().swapaxes(-1, -2))**2
        return np.exp(lam * (f - 1)).mean()
    return float(kernel(samples, samples) + kernel(truth, truth) - 2*kernel(samples, truth))


@torch.no_grad()
def snapshot(model, conditions, truth, lam):
    states = np.stack([model(c).numpy() for c in conditions])
    return dict(rmse=score(states[SPLIT:], truth[SPLIT:]), train_rmse=score(states[:SPLIT], truth[:SPLIT]),
                train_mmd2=kernel_error(states[:SPLIT], truth[:SPLIT], lam),
                heldout_mmd2=kernel_error(states[SPLIT:], truth[SPLIT:], lam))


def fit(seed, init, arm, steps, progress):
    started = time.perf_counter()
    kind, mode = arm.split("_")
    cfg = config(ARM_TYPE[kind], "L1", False)
    conditions, truth = controls(seed, SPLIT // 2)
    gates_rng = np.random.default_rng([seed, 473])
    plan_hash = hashlib.sha256()
    model = generator(seed, init)
    init_hash = hashlib.sha256(torch.nn.utils.parameters_to_vector(
        model.parameters()).detach().numpy().tobytes()).hexdigest()
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    # Fixed steps: keep physical resource counters without imposing the old early stops.
    audit = Audit(None)
    source = Source(truth[:SPLIT], "addressed", np.random.default_rng([seed, 483]), audit, sys.maxsize)
    hw = Backend(source, Meter(sys.maxsize), np.random.default_rng([seed, 474]))
    basis = None
    if kind == "label":
        with np.load(bank_path(seed)) as data:
            basis = data["basis"]
    snaps = {0: snapshot(model, conditions, truth, cfg["lambda"])}
    stats = Counter()
    error_sq = mean_sq = bias_sq = 0.
    loop_started = time.perf_counter()
    for step in range(1, steps+1):
        c = int(gates_rng.integers(SPLIT))
        gates = gates_rng.integers(12, size=D)
        plan_hash.update(bytes([c, *gates]))
        angles = model.parameters_for(conditions[c], model.noise)
        probes = shifted_probes(model, angles, gates)
        if mode == "shot":
            slopes = observation(ARM_TYPE[kind], cfg, hw, c, probes, gates, (basis,), stats)
            if kind == "drift":
                exact = fields(probes, truth[c], cfg)
                mean = exact["drift_mean"]
                mean_sq += float(np.mean(mean**2))
                error_sq += float(np.mean((slopes - mean)**2))
                bias_sq += float(np.mean((mean - exact["drift_exact"])**2))
        elif kind == "label":
            slopes = label_mean(probes, basis[c])
        else:
            slopes = fields(probes, truth[c], cfg)[arm]
        loss = -(angles.reshape(D, 12)[np.arange(D), gates] *
                 torch.as_tensor(12 * slopes, dtype=angles.dtype)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        opt.step()
        if step in CHECKPOINTS or step == steps:
            snaps[step] = snapshot(model, conditions, truth, cfg["lambda"])
        if step % 8 == 0 or step == steps:
            progress(step)
    loop_seconds = time.perf_counter() - loop_started
    # Replay check against the original finite-shot protocol for the common prefix.
    if mode == "shot":
        old = read(ARCHIVE / f"{seed}-addressed-1048576-{init}-{ARM_TYPE[kind]}-L1.json")
        for s in (0, 8, 32, 128):
            if s <= steps:
                np.testing.assert_allclose(snaps[s]["rmse"], old["snapshots"][str(s)]["rmse"],
                                           atol=3e-6, rtol=0, err_msg=f"Archive mismatch {seed}/{init}/{arm}/{s}")
    return dict(seed=seed, init=init, arm=arm, steps=steps, initial_hash=init_hash,
                schedule_hash=plan_hash.hexdigest(), snapshots=snaps, target_starts=audit.starts,
                model_bill=dict(hw.meter.count), candidates=dict(stats), peak_mib=measure_peak(),
                angle_noise_rms=(error_sq / steps)**.5 if arm == "drift_shot" else None,
                angle_mean_rms=(mean_sq / steps)**.5 if arm == "drift_shot" else None,
                angle_bias_rms=(bias_sq / steps)**.5 if arm == "drift_shot" else None,
                seconds=time.perf_counter()-started, loop_seconds=loop_seconds)


def self_check():
    cond, truth = controls(40004, 12)
    model = generator(40004, "structured")
    angles = model.parameters_for(cond[0], model.noise)
    gates = np.arange(D)
    probes = shifted_probes(model, angles, gates)
    # Independent direct differentiation of each frozen-support log partition.
    local = angles.detach().clone().requires_grad_()
    x = torch.zeros((D, D), dtype=torch.complex64)
    x[:, 0] = 1
    x = model.local(model.local(x, local[:, 0])*model.cz, local[:, 1])
    for bank in (truth[0], probes[0]):
        overlaps = (x @ torch.as_tensor(bank, dtype=x.dtype).conj().T).abs().square()
        weights = torch.exp(overlaps-1).mean(dim=1)
        oracle, _, mmd = exact_side(probes, bank, 1., 12)
        for value, expected in ((weights.log(), oracle), (weights, mmd)):
            grad, = torch.autograd.grad(value.sum(), local, retain_graph=True)
            np.testing.assert_allclose(grad.reshape(D, 12)[np.arange(D), gates].numpy(),
                                       expected, atol=3e-7, rtol=2e-5)
    # Stress empty batches on purpose. Compare original shot code to its finite-B mean.
    cfg = dict(config("A", "L1", False), batch=3)
    hw = Backend(Source(truth, "addressed", np.random.default_rng(132), Audit(None), sys.maxsize),
                 Meter(sys.maxsize), np.random.default_rng(261))
    draws = np.array([observation("A", cfg, hw, 0, probes, gates, None, Counter()) for _ in range(256)])
    predicted = fields(probes, truth[0], cfg)["drift_mean"]
    if np.any(abs(draws.mean(0) - predicted) > 5*draws.std(0, ddof=1)/np.sqrt(len(draws)) + .001):
        raise ValueError("Original shot estimator disagrees with the finite-batch oracle")


def paired(rows, left, right, step, init=None):
    seeds = sorted({r["seed"] for r in rows})
    values = []
    for seed in seeds:
        group = [r for r in rows if r["seed"] == seed and (init is None or r["init"] == init)]
        def avg(arm):
            return np.mean([r["snapshots"][str(step)]["rmse"] for r in group if r["arm"] == arm])
        values.append(avg(left)-avg(right))
    v = np.asarray(values)
    rng = np.random.default_rng(72081)
    limits = np.quantile(rng.choice(v, size=(20000, len(v))).mean(1), [.025, .975])
    return dict(left=left, right=right, step=step, init=init or "both", diff=float(v.mean()),
                low=float(limits[0]), high=float(limits[1]), sources=len(v))


NAMES = dict(drift_shot="有限测量漂移", drift_mean="有限估计器的精确期望", drift_exact="理想精确漂移",
             mmd_shot="有限测量 MMD", mmd_exact="理想精确 MMD", label_shot="有限测量标签监督",
             label_mean="同一重建标签的精确期望")


def summarize(folder, rows, steps, pilot):
    for seed, init in {(r["seed"], r["init"]) for r in rows}:
        group = [r for r in rows if (r["seed"], r["init"]) == (seed, init)]
        if (set(r["arm"] for r in group) != set(ARMS) or len(group) != len(ARMS) or
                any(len({r[k] for r in group}) != 1 for k in ("initial_hash", "schedule_hash", "steps"))):
            raise RuntimeError("Missing or unpaired training arms")
    history = [dict(seed=r["seed"], init=r["init"], arm=r["arm"], step=int(s), **metrics)
               for r in rows for s, metrics in r["snapshots"].items()]
    write_csv(folder/"curves.csv", history)
    ledger = [dict(seed=r["seed"], init=r["init"], arm=r["arm"], target=r["target_starts"],
                   model=r["model_bill"].get("model", 0), inverse=r["model_bill"].get("inverse", 0),
                   noise_rms=r["angle_noise_rms"], mean_rms=r["angle_mean_rms"], bias_rms=r["angle_bias_rms"],
                   seconds=r["seconds"], peak_mib=r["peak_mib"]) for r in rows]
    write_csv(folder/"resources.csv", ledger)
    mem = max(r["peak_mib"] for r in rows)
    if pilot:
        # Charge first-time optimizer setup once; later groups reuse loaded libraries.
        groups = len(SEEDS) * len(INITS)
        setup = [r["seconds"] - r["loop_seconds"] for r in rows]
        seconds = (sum(setup) + np.median(setup) * len(rows) * (groups-1)
                   + sum(r["loop_seconds"] for r in rows) * STEPS / steps * groups)
        scale = STEPS / steps * groups
        data = dict(estimated_seconds=float(seconds), peak_mib=mem, pilot_fits=len(rows),
                    pilot_steps=steps, estimated_new_target_starts=round(sum(r["target"] for r in ledger)*scale),
                    estimated_model_preparations=round(sum(r["model"] for r in ledger)*scale))
        save(folder/"timing.json", data)
        return data
    comparisons = [("drift_shot", "drift_exact"), ("drift_shot", "drift_mean"),
                   ("drift_mean", "drift_exact"), ("mmd_shot", "mmd_exact"),
                   ("drift_exact", "mmd_exact"), ("label_shot", "label_mean"),
                   ("drift_exact", "label_mean")]
    contrasts = [paired(rows, a, b, steps, init) for a,b in comparisons for init in (None, *INITS)]
    write_csv(folder/"paired.csv", contrasts)
    summary = {}
    for arm in ARMS:
        group = [r for r in rows if r["arm"] == arm]
        summary[arm] = {s: {k: float(np.mean([r["snapshots"][s][k] for r in group]))
                            for k in group[0]["snapshots"][s]} for s in group[0]["snapshots"]}
    final = str(steps)
    main = contrasts[0]
    if main["low"] > MARGIN:
        conclusion = "去掉有限估计误差后有实质改善，说明估计误差限制了本设置的训练。"
    elif main["low"] >= -MARGIN and main["high"] <= MARGIN:
        conclusion = "去掉有限估计误差对终点的作用落在预设相近范围内，应优先检查训练方向、参数化和优化。"
    elif main["high"] < -MARGIN:
        conclusion = "有限测量版终点更好，本设置中的随机更新可能有益。"
    else:
        conclusion = "区间尚不足以区分实质改善和较小差异。"
    parts = ["# Bell 源精确更新对照", f"8 个既有开发源，各含两种初始化，每臂 {steps} 步。"
             "指标是 8 个留出控制、四项 Pauli 二阶矩的 RMSE，越低越好。"
             f"主要配对差（有限测量减理想漂移）{main['diff']:+.4f}，源级 95% 区间 "
             f"[{main['low']:+.4f}, {main['high']:+.4f}]。{conclusion}",
             "|方法|初始留出误差|第 8 步|第 128 步|第 416 步|终点留出误差|终点训练控制误差|训练同核 MMD² 初始→终点|\n"
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm, h in summary.items():
        cells = "|".join(f"{h[t]['rmse']:.4f}" for t in ("0","8","128","416",final))
        parts[-1] += (f"\n|{NAMES[arm]}|{cells}|{h[final]['train_rmse']:.4f}|"
                      f"{h['0']['train_mmd2']:.4f} → {h[final]['train_mmd2']:.4f}|")
    parts.append("|配对差（前者减后者）|平均差|按源配对 95% 区间|\n|---|---:|---:|")
    for row in contrasts:
        if row["init"] == "both":
            parts[-1] += (f"\n|{NAMES[row['left']]} 减 {NAMES[row['right']]}|{row['diff']:+.4f}|"
                          f"[{row['low']:+.4f}, {row['high']:+.4f}]|")
    def component(a, b):
        return next(c for c in contrasts if c["init"] == "both" and (c["left"], c["right"]) == (a,b))
    noise = component("drift_shot", "drift_mean")
    empty = component("drift_mean", "drift_exact")
    parts.append(f"去掉随机测量波动的终点误差差值为 {noise['diff']:+.4f}，再去掉空候选规则的差值为 "
                 f"{empty['diff']:+.4f}。两项各自区间见表。它们描述不同训练轨迹的干预。")
    old = [read(ARCHIVE / f"{seed}-addressed-1048576-{init}-A-L1.json") for seed,init in product(SEEDS, INITS)]
    legacy = np.mean([r["end"]["rmse"] for r in old])
    old_steps = [r["steps"] for r in old]
    current = summary["drift_shot"][final]["rmse"]
    parts.append(f"同源、同接口的旧有限测量漂移终点为 {legacy:.4f}（{min(old_steps)}–{max(old_steps)} 步）。"
                 f"本轮固定步数为 {steps}，有限测量漂移与旧均值相差 {current-legacy:+.4f}。"
                 "历史终点仅作参照。检查点 0、8、32、128 已与三个有限测量组的存档逐次核对。")
    for init in INITS:
        c = next(x for x in contrasts if x["left"]=="drift_shot" and x["right"]=="drift_exact" and x["init"]==init)
        parts.append(f"{init} 初值下有限测量减理想漂移为 {c['diff']:+.4f}，"
                     f"源级区间 [{c['low']:+.4f}, {c['high']:+.4f}]。")
    drift = [r for r in rows if r["arm"]=="drift_shot"]
    def rms(key):
        return np.sqrt(np.mean([r[key]**2 for r in drift]))
    parts.append(f"沿有限测量漂移的实际训练轨迹，在相同控制和门坐标上，角度更新估计的随机误差 RMS "
                 f"为 {rms('angle_noise_rms'):.5f}，条件均值 RMS 为 {rms('angle_mean_rms'):.5f}，"
                 f"空候选偏差 RMS 为 {rms('angle_bias_rms'):.5f}。这些是 Adam 更新前的诊断。")
    parts.append("总体精确量只消除给定控制与门坐标下的测量采样，保留两种初始化及同一随机坐标日程。"
                 "核距离和四项物理量刻画的误差不同。若训练和留出误差表现不同，应分别解释；"
                 "即使两种漂移终点相近，也不能单凭此实验确诊对称卡点。")
    parts.append(f"单进程训练合计 {sum(r['seconds'] for r in rows):.1f} 秒，峰值 {mem:.0f} MiB。"
                 f"有限臂合计目标启动 {sum(r['target'] for r in ledger):,} 次；旧标签记录每源 1,048,576 次，"
                 "对两种初始化和标签组共用。resources.csv 单列模型制备及逆线路次数。")
    (folder/"report.md").write_text("\n\n".join(parts)+"\n", encoding="utf-8")
    save(folder/"summary.json", dict(arms=summary, main=main, conclusion=conclusion))
    return dict(completed=len(rows), peak_mib=mem)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("pilot", "run"), default="run")
    pilot = parser.parse_args().mode == "pilot"
    steps = PILOT_STEPS if pilot else STEPS
    jobs = list(product(SEEDS[:1] if pilot else SEEDS, INITS[:1] if pilot else INITS, ARMS))
    inputs = ("bell_exact_update.py", "copy_cost_training.py", "copy_cost_source.py", "copy_cost_stage1.py",
              "projected_source.py", "projected_circuit.py", "data.py")
    h = hashlib.sha256(str((sys.version, torch.__version__, np.__version__)).encode())
    for path in [*(ROOT/f for f in inputs), *(bank_path(s) for s in SEEDS)]:
        h.update(path.read_bytes())
    folder = ROOT / "results" / f"bell-exact-{'pilot' if pilot else 'dev'}-{h.hexdigest()[:12]}"
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with FileLock(str(folder/"active.lock"), timeout=0), threadpool_limits(1):
        paths = [folder/f"{seed}-{init}-{arm}.json" for seed,init,arm in jobs]
        initial = sum(path.is_file() for path in paths)
        bar = Progress(initial, len(jobs))
        completed = initial
        try:
            bar.show("checking exact updates")
            self_check()
            for (seed, init, arm), path in zip(jobs, paths):
                if path.is_file():
                    continue
                def update(step):
                    bar.done = completed
                    bar.show(f"{seed} {init} {arm} {step}/{steps}", step/steps)
                result = fit(seed, init, arm, steps, update)
                save(path, result)
                completed += 1
            out = summarize(folder, [read(path) for path in paths], steps, pilot)
        except BaseException:
            bar.done = completed
            bar.show("interrupted/failed", final=True)
            raise
        bar.done = bar.total
        bar.show("complete", final=True)
    print(folder, flush=True)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Timeout:
        sys.exit("This results directory is already in use.")
    except KeyboardInterrupt:
        sys.exit(130)
