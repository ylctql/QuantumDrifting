"""Paired 8-qubit experiments for the direction-preserving attraction update."""
import argparse
import itertools
import json
import math
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

from benchmark import Progress, measure_peak, save
import numpy as np
import torch
from filelock import FileLock
from threadpoolctl import threadpool_limits

from evaluation import energy, write_csv
from guarded_ar import EPSILON, TEMPERATURES, rescue, rms, step_field
from models import Generator, exp_map, inner
from multiscale_benchmark import CHECKPOINTS, ROOT, SHARED, TASKS, fingerprint
from scale_study import BATCH, LR, attraction, pauli_actions, score


SEEDS = tuple(range(5701, 5713))
STRESS_STEPS, PARTICLE_LR, NULL_BATCHES = 64, .12, 32
ARCHIVE = ROOT / "results" / ("multiscale-confirm-" + fingerprint((*SHARED, "multiscale.py", "multiscale_benchmark.py")))
PILOT = ROOT / "results" / ("scale-scale-" + fingerprint(SHARED))
KEY = fingerprint((*SHARED, "multiscale.py", "multiscale_benchmark.py", "guarded_ar.py", "guarded_ar_benchmark.py"))
OUT = ROOT / "results" / f"guarded-ar-{KEY}"


def archive_file(folder, task, seed):
    return folder / f"data-test-{task}-8-{TASKS[task][0]}-{seed}.npz"


def read_data(folder, task, seed):
    with np.load(archive_file(folder, task, seed)) as f:
        train, test = f["train"], f["test"]
    if train.shape != (96, 256) or test.shape != (256, 256):
        raise ValueError("Unexpected size of archived train/test set")
    return torch.as_tensor(train, dtype=torch.complex64), test


def fit(train, test, task, seed, arm, steps):
    torch.manual_seed(seed + 50000)
    model = Generator(256)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    batches = np.random.default_rng(seed + 60000)
    fallback_rng = torch.Generator().manual_seed(seed + 210000)
    actions = pauli_actions(8)
    counts, curve = Counter(), {}
    started = time.perf_counter()
    for step in range(1, steps + 1):
        target = train[batches.integers(len(train), size=BATCH)]
        x = model.sample(BATCH)
        if arm == "ar":
            loss = attraction(x, target, actions, TEMPERATURES)
        else:
            loss, _, info = step_field(x, target, actions, fallback_rng, arm)
            counts[info["action"]] += 1
            counts["positive_d2"] += int(info["d2"] > 1e-14)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        opt.step()
        if step in CHECKPOINTS or step == steps:
            curve[str(step)] = score(model, test, task, seed)
    return dict(curve=curve, counts=dict(counts), seconds=time.perf_counter() - started)


def null_test(train, seed, steps=NULL_BATCHES):
    rng = torch.Generator().manual_seed(seed + 220000)
    actions = pauli_actions(8)
    counts = Counter()
    for _ in range(steps):
        x, target = (train[torch.randint(len(train), (BATCH,), generator=rng)] for _ in range(2))
        _, _, info = step_field(x.requires_grad_(), target, actions, rng, "guard")
        counts[info["action"]] += 1
        counts["positive_d2"] += int(info["d2"] > 1e-14)
    return dict(counts)


def phase_pairs(phase):
    states = torch.zeros(BATCH, 256, dtype=torch.complex128)
    states[:, 0] = 1 / math.sqrt(2)
    states[::2, -1] = phase / math.sqrt(2)
    states[1::2, -1] = -phase / math.sqrt(2)
    return states


def stress_metrics(x, target):
    # Exact expectation for the equal-weight atomic laws (including the diagonal).
    def chord(a, b):
        infidelity = 1 - (a @ b.conj().T).abs().square()
        return torch.where(infidelity > 1e-13, infidelity, 0.).sqrt().mean()
    logical_x = 2 * (x[:, 0].conj() * x[:, -1]).real
    return dict(energy=float(2 * chord(x, target) - chord(x, x) - chord(target, target)),
                abs_x=float(logical_x.abs().mean()),
                imbalance=abs(float((logical_x > 0).double().mean()) - .5))


def stress(seed, steps=STRESS_STEPS):
    target = phase_pairs(1.)
    actions = pauli_actions(8)
    records = []
    for case, phase in (("locked", 1j), ("near", 1j * np.exp(.02j)), ("matched", 1.)):
        for arm in ("ar", "scale_only", "guard"):
            rng = torch.Generator().manual_seed(seed + 230000)
            states = phase_pairs(phase)
            initial = stress_metrics(states, target)
            counts, first_hit = Counter(), None
            for step in range(1, steps + 1):
                _, field, info = step_field(states.detach().requires_grad_(), target, actions, rng, arm, exact=True)
                if step == 1:
                    first = info
                counts[info["action"]] += 1
                with torch.no_grad():
                    states = exp_map(states, PARTICLE_LR * field)
                    final = stress_metrics(states, target)
                if first_hit is None and final["abs_x"] >= .5 and final["imbalance"] <= .2:
                    first_hit = step
            records.append(dict(case=case, arm=arm, initial=initial, final=final, first=first,
                                first_hit=first_hit, counts=dict(counts)))
    return records


def measured_trap(train, test, seed, steps=STRESS_STEPS):
    """Wrong X phase for a measured Y target, using the same archived preparations."""
    actions = pauli_actions(8)
    results = {}
    for arm in ("ar", "scale_only", "guard"):
        batches = np.random.default_rng(seed + 240000)
        rng = torch.Generator().manual_seed(seed + 250000)
        x = phase_pairs(1.).to(torch.complex64)
        counts = Counter()
        first_hit = None
        for step in range(1, steps + 1):
            y = train[batches.integers(len(train), size=BATCH)]
            _, field, info = step_field(x.detach().requires_grad_(), y, actions, rng, arm)
            if step == 1:
                first = info
            counts[info["action"]] += 1
            with torch.no_grad():
                x = exp_map(x, PARTICLE_LR * field)
                logical_y = 2 * (x[:, 0].conj() * x[:, -1]).imag
                strength = float(logical_y.abs().mean())
                imbalance = abs(float((logical_y > 0).float().mean()) - .5)
                if first_hit is None and strength >= .5 and imbalance <= .2:
                    first_hit = step
        results[arm] = dict(energy=energy(x.numpy().astype(np.complex128), test),
                            abs_y=strength, imbalance=imbalance, first_hit=first_hit, first=first, counts=dict(counts),
                            outside_code=float((1-x[:, 0].abs().square()-x[:, -1].abs().square()).mean()))
    return results


def run_case(task, seed):
    torch.set_num_threads(1)
    with threadpool_limits(1):
        start = time.perf_counter()
        if task == "stress":
            data = dict(records=stress(seed))
        else:
            train, test = read_data(ARCHIVE, task, seed)
            arms = ("ar", "guard") if seed % 2 else ("guard", "ar")
            runs = {arm: fit(train, test, task, seed, arm, CHECKPOINTS[-1]) for arm in arms}
            data = dict(runs=runs, null=null_test(train, seed))
            if task == "phase_y":
                data["measured_trap"] = measured_trap(train, test, seed)
        save(OUT / f"{task}-{seed}.json", dict(task=task, seed=seed, **data,
             seconds=time.perf_counter()-start, peak_mib=measure_peak()))


def summary():
    paired, stress_rows = [], []
    lines = ["# 8 比特吸引–排斥最小修改", "",
             "两个方法复用同一套重建态、随机种子和优化器。主指标为 1,200 步的独立留出弦距离能量误差，越低越好。", "",
             "|任务|原版|修改版|配对差及逐项 95% 区间|胜/平/负|放大步数|兜底步数|", "|---|---:|---:|---|---|---:|---:|"]
    resources, null_lines = [], []
    for task in TASKS:
        rows = [json.loads((OUT / f"{task}-{seed}.json").read_text()) for seed in SEEDS]
        resources.extend(rows)
        totals = sum((Counter(r["runs"]["guard"]["counts"]) for r in rows), Counter())
        null = sum((Counter(r["null"]) for r in rows), Counter())
        for step in CHECKPOINTS:
            for metric in rows[0]["runs"]["ar"]["curve"][str(step)]:
                a, b = (np.array([r["runs"][arm]["curve"][str(step)][metric] for r in rows]) for arm in ("ar", "guard"))
                delta = b - a
                lo, hi = np.quantile(np.random.default_rng(23011).choice(delta, (20000, len(delta))).mean(1), [.025, .975])
                paired.append(dict(task=task, step=step, metric=metric, ar=a.mean(), guard=b.mean(), delta=delta.mean(),
                                   ci_low=lo, ci_high=hi, lower=int(sum(delta < 0)), ties=int(sum(delta == 0))))
                if step == CHECKPOINTS[-1] and metric == "energy":
                    lines.append(f"|{task}|{a.mean():.5f}|{b.mean():.5f}|{delta.mean():+.5f} [{lo:+.5f}, {hi:+.5f}]|"
                                 f"{sum(delta<0)}/{sum(delta==0)}/{sum(delta>0)}|{totals['scale']}|{totals['rescue']}|")
        null_lines.append(f"{task} 同分布重采样的 {NULL_BATCHES*len(rows)} 批中，正差异估计 {null['positive_d2']} 批，"
                          f"放大 {null['scale']} 批，兜底 {null['rescue']} 批。")
    lines.extend(["", *null_lines, "", "两个任务各有 14,400 个修改版训练步。负配对差表示误差下降。"
                  "事先约定 0.01 为可接受的误差增加量，用区间上限判定。区间未做跨任务多重校正。", "",
                  "|理想 GHZ 初态|方法|末步误差|末步平均绝对逻辑 X|曾达标|末步达标|首步兜底次数|",
                  "|---|---|---:|---:|---:|---:|---:|"])
    for seed in SEEDS:
        result = json.loads((OUT / f"stress-{seed}.json").read_text())
        resources.append(result)
        for r in result["records"]:
            stress_rows.append(dict(seed=seed, case=r["case"], arm=r["arm"], first_hit=r["first_hit"],
                                    first_action=r["first"]["action"], first_a=r["first"]["ar_rms"], first_d2=r["first"]["d2"],
                                    first_rms=r["first"]["rms"], **r["final"], **r["counts"]))
    for case, arm in itertools.product(("locked", "near", "matched"), ("ar", "scale_only", "guard")):
        group = [r for r in stress_rows if (r["case"], r["arm"]) == (case, arm)]
        hits = sum(r["first_hit"] is not None for r in group)
        retained = sum(r["abs_x"] >= .5 and r["imbalance"] <= .2 for r in group)
        lines.append(f"|{case}|{arm}|{np.mean([r['energy'] for r in group]):.5f}|{np.mean([r['abs_x'] for r in group]):.4f}|"
                     f"{hits}/{len(group)}|{retained}/{len(group)}|{sum(r['first_action']=='rescue' for r in group)}|")
    lines += ["", "理想对照直接移动等权纯态粒子。到达阈值要求平均绝对逻辑 X 至少 0.5、两峰比例偏差至多 0.2。"
              "matched 初始已在目标上，应结合末步误差与首步兜底判断误触发。", "",
              "低预算 GHZ 另从错误的 X 双峰出发，用每态 2,048 份拷贝的重建态训练粒子，以独立的 Y 双峰留出态评分。", "",
              "|方法|末步留出误差|末步平均绝对逻辑 Y|末步达标种子|兜底步数|", "|---|---:|---:|---:|---:|"]
    for arm in ("ar", "scale_only", "guard"):
        group = [r["measured_trap"][arm] for r in resources if "measured_trap" in r]
        retained = sum(r["abs_y"] >= .5 and r["imbalance"] <= .2 for r in group)
        lines.append(f"|{arm}|{np.mean([r['energy'] for r in group]):.5f}|{np.mean([r['abs_y'] for r in group]):.4f}|"
                     f"{retained}/{len(group)}|{sum(r['counts'].get('rescue',0) for r in group)}|")
    lines += ["", f"各任务组的累计工作进程时间为 {sum(r['seconds'] for r in resources):.1f} 秒，单工作进程峰值为 "
              f"{max(r['peak_mib'] for r in resources):.0f} MiB。"]
    for arm in ("ar", "guard"):
        times = [r["runs"][arm]["seconds"] for r in resources if "runs" in r]
        lines.append(f"{arm} 每次训练的中位时间为 {np.median(times):.2f} 秒。")
    write_csv(OUT / "paired.csv", paired)
    write_csv(OUT / "stress.csv", stress_rows)
    tmp = OUT / "report.tmp"
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(OUT / "report.md")


def calibrate():
    torch.set_num_threads(1)
    with threadpool_limits(1):
        train, test = read_data(PILOT, "phase_y", 3701)
        # Exercise the two singular cases separately from the runtime sample.
        target = phase_pairs(1.)
        x = phase_pairs(1j).requires_grad_()
        rng = torch.Generator().manual_seed(149)
        _, field, locked = step_field(x, target, pauli_actions(8), rng, "guard", exact=True)
        _, _, matched = step_field(target.clone().requires_grad_(), target, pauli_actions(8), rng, "guard", exact=True)
        expected = np.mean([1 + math.exp(-1/t) - 2*math.exp(-1/(math.sqrt(2)*t)) for t in TEMPERATURES])
        assert abs(locked["d2"] - expected) < 1e-10 and locked["action"] == "rescue"
        assert abs(rms(field) - locked["floor"]) < 1e-12 and matched["action"] == "keep"
        assert matched["floor"] == 0 and matched["rms"] < 1e-12
        orthogonal = torch.zeros_like(target)
        orthogonal[:, 1] = 1
        cut = rescue(target, orthogonal, rng)
        assert abs(rms(cut) - 1) < 1e-12 and inner(target, cut).abs().max() < 1e-12
        # Confirm equality of parameter gradients on a regular unmodified update.
        torch.manual_seed(123)
        probe = Generator(256)
        generated = probe.sample(BATCH)
        baseline = attraction(generated, train[:BATCH], pauli_actions(8), TEMPERATURES)
        guarded, _, info = step_field(generated, train[:BATCH], pauli_actions(8), rng, "guard")
        assert info["action"] != "rescue"
        factor = max(1., info["floor"] / info["ar_rms"])
        lhs = torch.autograd.grad(guarded, list(probe.parameters()), retain_graph=True)
        rhs = torch.autograd.grad(baseline, list(probe.parameters()))
        for g, original in zip(lhs, rhs):
            torch.testing.assert_close(g, original * factor, atol=2e-7, rtol=1e-5)
        fit(train, test, "phase_y", 3701, "ar", 4)
        times = {arm:fit(train, test, "phase_y", 3701, arm, 64)["seconds"] for arm in ("ar", "guard")}
        start = time.perf_counter()
        sample = stress(3701, 8)
        print(dict(steps=64, seconds=times, stress_8_steps=time.perf_counter()-start, peak_mib=measure_peak(),
                   locked_d2=locked["d2"], matched_rms=matched["rms"], stress_records=len(sample)), flush=True)


def run(workers):
    jobs = list(itertools.product(SEEDS, ("stress", *TASKS)))
    for seed in SEEDS:
        for task in TASKS:
            path = archive_file(ARCHIVE, task, seed)
            if not path.is_file():
                raise FileNotFoundError(path)
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"Output: {OUT}", flush=True)
    with FileLock(str(OUT / "active.lock"), timeout=0):
        save(OUT / "protocol.json", dict(seeds=SEEDS, archive=str(ARCHIVE), train_states=96, test_states=256,
             batch=BATCH, checkpoints=CHECKPOINTS, primary_step=1200, tolerance=.01, copies={k:v[0] for k,v in TASKS.items()},
             epsilon=EPSILON, temperatures=TEMPERATURES, certificate_bandwidths="sqrt(2) * temperatures",
             regular_estimator="off-diagonal U statistic; positive part before sqrt", ideal_estimator="exact atomic weights",
             zero_tolerance="32 * dtype epsilon", d2_zero_tolerance=1e-14, particle_steps=STRESS_STEPS,
             particle_lr=PARTICLE_LR, null_batches=NULL_BATCHES, torch=str(torch.__version__), workers=workers))
        todo = [(s,t) for s,t in jobs if not (OUT / f"{t}-{s}.json").exists()]
        progress = Progress(len(jobs)-len(todo), len(jobs))
        progress.show("paired training / GHZ controls")
        pool = ProcessPoolExecutor(max_workers=workers)
        pending = {}
        queue = iter(todo)
        try:
            while True:
                while len(pending) < workers:
                    job = next(queue, None)
                    if job is None:
                        break
                    seed, task = job
                    pending[pool.submit(run_case, task, seed)] = task
                if not pending:
                    break
                finished, _ = wait(pending, timeout=.6, return_when=FIRST_COMPLETED)
                for f in finished:
                    f.result()
                    del pending[f]
                    progress.done += 1
                progress.show("active: " + ", ".join(pending.values()))
            summary()
            timing = dict(session_wall_seconds=time.perf_counter()-progress.start, completed_at_start=progress.start_done,
                          groups_completed_this_session=len(todo), total_groups=len(jobs), workers=workers)
            if todo or not (OUT / "timing.json").exists():
                save(OUT / "timing.json", timing)
            progress.show("complete", final=True)
            print(OUT / "report.md", flush=True)
        except BaseException as exc:
            progress.show(f"stopped ({type(exc).__name__}); saved groups can resume", final=True)
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    parser.add_argument("--calibrate", action="store_true")
    args = parser.parse_args()
    if args.calibrate:
        calibrate()
    else:
        run(args.workers)
