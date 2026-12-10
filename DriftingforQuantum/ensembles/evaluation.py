"""Independent distribution scores, repeated inference timings, paired report."""

import csv
import json
import time
from collections import defaultdict
import numpy as np
import torch
from models import features


def chord(a, b):
    f = np.abs(a @ b.conj().T)**2
    return np.sqrt(np.maximum(0, 1-np.minimum(f, 1)))


def offdiag(a):
    return (a.sum() - a.trace()) / (len(a)*(len(a)-1))


def energy(a, b):
    return float(2*chord(a, b).mean() - offdiag(chord(a, a)) - offdiag(chord(b, b)))


@torch.no_grad()
def evaluate(model, method, target, decoy, held, seed, timing):
    scores = {}
    for k in ((1, 4, 12, 32) if method == "diffusion" else (1,)):
        torch.manual_seed(seed)
        sample = model.sample(len(target), k)
        a = sample.numpy().astype(np.complex128)
        e = energy(a, target)
        m = features(sample, held).numpy()
        m_target = features(torch.as_tensor(target, dtype=torch.complex64), held).numpy()
        scores[str(k)] = dict(energy=e, moment_rmse=float(np.sqrt(np.mean(
            (np.mean(m*m, 0)-np.mean(m_target*m_target, 0))**2))))
        if len(decoy):
            scores[str(k)]["decoy_margin"] = energy(a, decoy) - e
        if timing:
            for batch in (1, 64):
                model.sample(batch, k)
                trials = []
                for _ in range(7):
                    start = time.perf_counter()
                    for _ in range(3):
                        model.sample(batch, k)
                    trials.append((time.perf_counter()-start)*1000/3)
                scores[str(k)][f"ms_batch{batch}"] = float(np.median(trials))
    return scores


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def report(folder):
    records = [json.loads(p.read_text()) for p in sorted(folder.glob("run-*.json"))]
    tests = [r for r in records if r["stage"] == "test"]
    groups = defaultdict(list)
    latency = defaultdict(dict)
    scores = defaultdict(dict)
    for r in tests:
        for k, metrics in r["scores"].items():
            key = (r["task"], r["n"], r["method"], int(k))
            groups[key].append(metrics)
            scores[key][r["seed"]] = metrics["energy"]
            latency[key][r["seed"]] = [metrics["ms_batch1"], metrics["ms_batch64"]]
    means, pairs, speed = [], [], []
    for (task, n, method, k), samples in sorted(groups.items()):
        means.append(dict(task=task, qubits=n, method=method, nfe=k, seeds=len(samples),
                          **{key:float(np.mean([s[key] for s in samples])) for key in samples[0]}))
        if method == "drift":
            continue
        ref = (task, n, "drift", 1)
        key = (task, n, method, k)
        seeds = sorted(scores[ref].keys() & scores[key].keys())
        if not seeds:
            continue
        delta = np.array([scores[ref][s] - scores[key][s] for s in seeds])
        row = dict(task=task, qubits=n, baseline=method, nfe=k, seeds=len(seeds),
                   drift_minus_baseline=float(delta.mean()))
        if len(seeds) >= 5:
            rng = np.random.default_rng(9876)
            lo, hi = np.quantile(rng.choice(delta, (10000,len(delta))).mean(1), [.025,.975])
            row.update(ci_low=float(lo), ci_high=float(hi))
        pairs.append(row)
        if method == "diffusion":
            ratios = np.array([np.array(latency[key][s])/latency[ref][s] for s in seeds])
            speed.append(dict(**row, median_latency_ratio=float(np.median(ratios[:,0])),
                              median_batch64_ratio=float(np.median(ratios[:,1])),
                              mean_quality_within_001=bool(delta.mean() >= -.01)))
    write_csv(folder/"summary.csv", means)
    write_csv(folder/"paired.csv", pairs)
    write_csv(folder/"inference.csv", speed)
    lines = ["# 纯态系综对照实验", "",
             "主指标是独立留出样本的弦距离能量统计量，越低越好。无偏估计可略低于零。",
             "下表为跨测试种子均值，扩散列使用 32 步。完整步数扫描、单样本和批量计时见 inference.csv。",
             "", "|任务|比特|种子|新漂移|同核 MMD|吸引–排斥|射影扩散|", "|---|---:|---:|---:|---:|---:|---:|"]
    index = {(r["task"],r["qubits"],r["method"],r["nfe"]):r for r in means}
    for task,n in sorted({(r["task"],r["qubits"]) for r in means}):
        entries = [index.get((task,n,m,k)) for m,k in (("drift",1),("mmd",1),("attraction",1),("diffusion",32))]
        if all(entries):
            lines.append(f"|{task}|{n}|{entries[0]['seeds']}|"+"|".join(f"{r['energy']:.4f}" for r in entries)+"|")
    lines += ["", "paired.csv 的差值为新漂移减基线；至少五个种子时报告逐项配对 bootstrap 95% 区间。",
              "summary.csv 另含留出观测量二阶矩 RMSE 和相干任务的错误目标减正确目标的能量距离。",
              "inference.csv 中比值是扩散时间除以新漂移时间。均值容差取 0.01，仅作描述性质量配对。",
              "数据访问为同一批有限拷贝的协变 POVM 重建态。计时为 CPU 生成经典态矢量，不含量子线路制备。"]
    tmp = folder/"report.tmp"
    tmp.write_text("\n".join(lines)+"\n", encoding="utf-8")
    tmp.replace(folder/"report.md")
