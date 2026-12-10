"""Pair the original and guarded attraction fields on two quantum ensemble tasks."""
import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
import time

from benchmark import Progress, measure_peak, save
import numpy as np
import torch
from filelock import FileLock
from threadpoolctl import threadpool_limits

from evaluation import write_csv
from guarded_ar import EPSILON, TEMPERATURES, step_field
from models import Generator, LATENT, exp_map, horizontal
from multiscale_benchmark import ROOT, SHARED, fingerprint
from scale_study import BATCH, LR, attraction, pauli_actions
from trajectory_graph_data import COPIES, DEPTH, HOLDOUT, MONITOR_RATE, TRAIN, scores, training_data


STEPS = {"trajectory": 1200, "graph_exact": 160, "graph_measured": 160}
INTERVAL = {"trajectory": 25, "graph_exact": 8, "graph_measured": 8}
LABEL = {"trajectory": "受监测电路", "graph_exact": "理想环图态", "graph_measured": "有限测量环图态"}
SEEDS = tuple(range(7101, 7113))
PARTICLE_STEP = .12
WARMED = set()
KEY = fingerprint((*SHARED, "multiscale_benchmark.py", "guarded_ar.py", "trajectory_graph_data.py", "trajectory_graph_benchmark.py"))


def fit(task, train, ref, seed, arm, steps):
    torch.manual_seed(seed + 50000)
    batches = np.random.default_rng(seed + 60000)
    fallback = torch.Generator().manual_seed(seed + 210000)
    network = task == "trajectory"
    exact = task == "graph_exact"
    dtype = torch.complex128 if exact else torch.complex64
    source = torch.tensor(train, dtype=dtype)
    actions = pauli_actions(6 if network else 5)
    if network:
        model = Generator(64)
        opt = torch.optim.Adam(model.parameters(), lr=LR)
        eval_rng = torch.Generator().manual_seed(seed + 80000)
        latents = torch.randn(HOLDOUT, LATENT, generator=eval_rng)
    else:
        table = torch.eye(32, dtype=dtype)
    counts, curve = Counter(), []
    first = None
    train_seconds = 0.
    start = time.perf_counter()
    for step in range(steps + 1):
        if step:
            y = source if exact else source[batches.integers(len(source), size=BATCH)]
            if network:
                x = model.sample(BATCH)
            elif exact:
                x = table.detach().requires_grad_()
            else:
                # Uniform categorical sampler. Repeated latent IDs share their update.
                ids = torch.from_numpy(batches.integers(len(table), size=BATCH))
                x = table[ids].detach().requires_grad_()
            if arm == "guard":
                loss, field, diag = step_field(x, y, actions, fallback, arm, exact)
                counts[diag["action"]] += 1
                if step == 1:
                    first = diag
            else:
                loss = attraction(x, y, actions, TEMPERATURES)
                if not network:
                    grad, = torch.autograd.grad(loss, x)
                    field = horizontal(x.detach(), -len(x) * grad)
            if network:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                opt.step()
            else:
                with torch.no_grad():
                    update = field if exact else torch.zeros_like(table).index_add_(0, ids, field)
                    table = exp_map(table, PARTICLE_STEP * update)
        if step % INTERVAL[task] == 0 or step == 1 or step == steps:
            train_seconds += time.perf_counter() - start if step else 0.
            with torch.no_grad():
                x_eval = model(latents) if network else table
                stats = scores(task, x_eval.numpy(), ref)
            curve.append(dict(step=step, seconds=train_seconds, **stats))
            start = time.perf_counter()
    return dict(curve=curve, counts=dict(counts), first=first, training_seconds=train_seconds)


def run_pair(task, seed, steps, folder):
    torch.set_num_threads(1)
    with threadpool_limits(1):
        start = time.perf_counter()
        train, ref, checks = training_data(task, seed)
        prep = time.perf_counter()-start
        warm_start = time.perf_counter()
        if task not in WARMED:
            for arm in ("ar", "guard"):
                fit(task, train, ref, seed+77000, arm, 3)
            WARMED.add(task)
        warm_seconds = time.perf_counter()-warm_start
        order = ("ar", "guard") if seed % 2 else ("guard", "ar")
        arms = {arm: fit(task, train, ref, seed, arm, steps) for arm in order}
        if task == "graph_exact":
            if arms["guard"]["first"]["action"] != "rescue":
                raise ArithmeticError("Expected a physical zero field at the ideal graph initialization")
        record = dict(task=task, seed=seed, steps=steps, data_seconds=prep, warm_seconds=warm_seconds, checks=checks, arms=arms,
                      seconds=time.perf_counter()-start, peak_mib=measure_peak())
        save(folder / f"{task}-{seed}.json", record)


def summarize(folder, seeds):
    results, details = [], []
    lines = ["# 量子轨迹与五比特环图态", "", "表中差值为修改版减原版。主指标越低越好。区间为按种子配对的逐项 95% 自助区间。", "",
             "|任务|比较|原版|修改版|平均差 [95% 区间]|原版/修改版平均步数|", "|---|---|---:|---:|---|---:|"]
    if len(seeds) == 1:
        lines[2] = "单种子短程校准仅用于验收和计时。表中区间退化为该种子的差值。"
    for task in STEPS:
        rows = [json.loads((folder / f"{task}-{s}.json").read_text(encoding="utf-8")) for s in seeds]
        primary = "entropy_w1" if task == "trajectory" else "mode_tv"
        for budget in ("steps", "time"):
            values = []
            for r in rows:
                arms = r["arms"]
                limit = min(v["training_seconds"] for v in arms.values())
                points = {}
                for arm, v in arms.items():
                    available = v["curve"]
                    points[arm] = available[-1] if budget == "steps" else next(
                        p for p in reversed(available) if p["seconds"] <= limit)
                values.append(points)
            for metric in values[0]["ar"]:
                if metric in ("step", "seconds"):
                    continue
                a, b = (np.array([p[m][metric] for p in values]) for m in ("ar", "guard"))
                delta = b - a
                lo, hi = np.quantile(np.random.default_rng(111).choice(delta, (20000, len(delta))).mean(1), [.025, .975])
                step_a, step_b = (np.mean([p[m]["step"] for p in values]) for m in ("ar", "guard"))
                results.append(dict(task=task, budget=budget, metric=metric, ar=a.mean(), guard=b.mean(),
                                    delta=delta.mean(), ci_low=lo, ci_high=hi, ar_steps=step_a, guard_steps=step_b))
                if metric == primary:
                    label = "相同步数" if budget == "steps" else "相同训练时间上限"
                    lines.append(f"|{LABEL[task]}|{label}|{a.mean():.4f}|{b.mean():.4f}|{delta.mean():+.4f} "
                                 f"[{lo:+.4f}, {hi:+.4f}]|{step_a:.0f}/{step_b:.0f}|")
        counts = sum((Counter(r["arms"]["guard"]["counts"]) for r in rows), Counter())
        details.append(f"{LABEL[task]}共 {sum(counts.values())} 步，放大 {counts['scale']} 步，备用方向触发 {counts['rescue']} 步。")
        if task == "trajectory":
            positive = np.mean([r["checks"]["wrong_target_w1"] for r in rows])
            repeat = np.mean([r["checks"]["target_repeat_w1"] for r in rows])
            details.append(f"同一目标两批独立轨迹的纠缠分布距离为 {repeat:.4f} bit，随机 Z 对照与目标距离为 {positive:.4f} bit。")
        else:
            for arm in ("ar", "guard"):
                recovered = [r["arms"][arm]["curve"][-1]["modes_found"] for r in rows]
                details.append(f"{LABEL[task]}的 {arm} 平均覆盖 {np.mean(recovered):.1f}/32 个模式。")
        for arm in ("ar", "guard"):
            secs = np.median([r["arms"][arm]["training_seconds"] for r in rows])
            details.append(f"{LABEL[task]}的 {arm} 单次训练中位耗时 {secs:.2f} 秒。")
    lines += ["", *[f"- {s}" for s in details], "",
              "等时比较对每个种子取两法中较短的训练时间，使用各自未超时的最后一个检查点。训练计时排除预热、共用数据准备与评分。"
              "轨迹每 25 步、图态每 8 步保存一次，时间对齐有相应粒度。", "",
              "轨迹主指标为半链二阶 Rényi 纠缠熵分布的 Wasserstein 距离（bit）。图态主指标为含未识别样本的模式概率总变差距离。"
              "最近图态保真度达到 0.8 才计入该模式。理想图态用全部 32 个目标，备用方向沿用原实现的随机无放回配对。"
              "有限测量图态的目标和生成态均有放回抽批。单次训练耗时及区间均为描述性结果。"]
    write_csv(folder / "paired.csv", results)
    tmp = folder / "report.tmp"
    tmp.write_text("\n".join(lines)+"\n", encoding="utf-8")
    tmp.replace(folder / "report.md")


def run(workers, calibrate):
    seeds = (7010,) if calibrate else SEEDS
    steps = dict(trajectory=75, graph_exact=32, graph_measured=32) if calibrate else STEPS
    name = "calibration" if calibrate else "full"
    folder = ROOT / "results" / f"trajectory-graph-{name}-{KEY}"
    folder.mkdir(parents=True, exist_ok=True)
    print(f"Output: {folder}", flush=True)
    with FileLock(str(folder / "active.lock"), timeout=0):
        jobs = [(task, seed) for seed in seeds for task in steps]
        todo = [(t,s) for t,s in jobs if not (folder / f"{t}-{s}.json").is_file()]
        progress = Progress(len(jobs)-len(todo), len(jobs))
        progress.show("paired training / preparing targets")
        save(folder / "protocol.json", dict(mode=name, seeds=seeds, steps=steps, copies=COPIES, batch=BATCH,
             lr=LR, particle_step=PARTICLE_STEP, epsilon=EPSILON, temperatures=TEMPERATURES, depth=DEPTH,
             monitor_rate=MONITOR_RATE, training_states=TRAIN, trajectory_holdout=HOLDOUT, interval=INTERVAL,
             primary={"trajectory":"entropy_w1", "graph_exact":"mode_tv", "graph_measured":"mode_tv"},
             graph_confidence=.8, torch=str(torch.__version__), workers=workers))
        pool = ProcessPoolExecutor(max_workers=workers)
        queue, active = iter(todo), {}
        try:
            while True:
                while len(active) < workers:
                    job = next(queue, None)
                    if job is None:
                        break
                    t,s = job
                    active[pool.submit(run_pair,t,s,steps[t],folder)] = f"{t}/{s}"
                if not active:
                    break
                done, _ = wait(active, timeout=.5, return_when=FIRST_COMPLETED)
                for future in done:
                    future.result()
                    del active[future]
                    progress.done += 1
                progress.show("active " + ", ".join(active.values()))
            summarize(folder, seeds)
            if todo:
                save(folder / "timing.json", dict(session_seconds=time.perf_counter()-progress.start,
                     completed_at_start=progress.start_done, finished_this_session=len(todo), workers=workers))
            progress.show("complete", final=True)
            print(folder / "report.md", flush=True)
        except BaseException as exc:
            progress.show(f"stopped ({type(exc).__name__}); completed pairs saved", final=True)
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, choices=range(1,5), default=3)
    parser.add_argument("--calibrate", action="store_true")
    args = parser.parse_args()
    run(args.workers, args.calibrate)
