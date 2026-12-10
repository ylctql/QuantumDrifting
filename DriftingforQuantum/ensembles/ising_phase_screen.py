"""Time or run the paired ISING-001 screen. Completed source packets are reusable."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

from benchmark import save
from filelock import FileLock
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from unravel_console import Progress

from ising_phase_training import (CHECKS, COPIES, MOVING, PARTICLES, RATES, RECORDS,
                                  STEPS, distribution, fitted_weights, prepare,
                                  score, train_motion)

HERE = Path(__file__).resolve().parent
ALL = (*MOVING, "weight", "reassign")
SIZES = (6, 8)
FIELDS = (.65, .85)
EQUAL = np.full(PARTICLES, 1/PARTICLES)


def directory():
    files = [Path(__file__), HERE/"ising_phase_training.py", HERE/"models.py", HERE/"data.py",
             HERE.parent/"research/cards/ISING-001.md"]
    hashes = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    spec = dict(hashes=hashes, torch=str(torch.__version__), numpy=np.__version__)
    signature = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:12]
    folder = HERE/"results"/f"ising-phase-{signature}"
    folder.mkdir(parents=True, exist_ok=True)
    return folder, spec


def paired_cases():
    dev = [("tune", n, .65, 71300+n, .75) for n in SIZES]
    test = [("test", n, h, 71500+100*i+10*j+k, (.75, .25, .75)[k])
            for i,n in enumerate(SIZES) for j,h in enumerate(FIELDS) for k in range(3)]
    null = [("balanced", n, .85, 71800+n, .5) for n in SIZES]
    return dev + test + null


def fit_case(case, rates, progress):
    stage, n, h, seed, p = case
    start_time = time.perf_counter()
    label = f"{stage} N={n} h={h} seed={seed}"
    progress.show(label+" source")
    data, (down, truths, mix, info, val) = prepare(n, h, seed, p, validation=stage=="tune")
    if stage == "tune":
        target = distribution(val, np.full(len(val), 1/len(val)), down, n)
    else:
        target = distribution(truths, mix, down, n)
    out = dict(stage=stage, n=n, h=h, seed=seed, p=p, source=info,
               target_hist=target[0].tolist(), target_branch=target[1].tolist(), results={})
    now = time.perf_counter()
    options = [(method, rate) for method in MOVING
               for rate in (RATES if stage=="tune" else (rates[method],))]
    for i, (method, rate) in enumerate(options):
        def tick(fraction):
            progress.show(f"{label} {method}@{rate:g}", (i+fraction)/len(options))
        snapshots = train_motion(data, method, rate, tick)
        if stage == "tune":
            metrics = score(snapshots[STEPS], EQUAL, target, down, n)
            out["results"].setdefault(method, []).append(dict(rate=rate, score=metrics["severity"]))
        else:
            out["results"][method] = {str(t): score(snapshots[t], EQUAL, target, down, n) for t in CHECKS}
    if stage == "tune":
        out["rates"] = {m:min(opts, key=lambda opt: opt["score"])["rate"]
                        for m,opts in out["results"].items()}
    else:
        weights, q = fitted_weights(data)
        x = data[1].numpy()
        # A discrete feasible allocation using only the measured fit. Both methods retain
        # the balanced initial templates; reassign repeats labels within each branch.
        count = round(PARTICLES*q)
        half = PARTICLES//2
        ids = np.r_[np.arange(count)%half, half+np.arange(PARTICLES-count)%half]
        out["fitted_q"] = q
        out["results"]["weight"] = {str(STEPS):score(x, weights, target, down, n)}
        out["results"]["reassign"] = {str(STEPS):score(x[ids], EQUAL, target, down, n)}
    out["prep_seconds"] = now-start_time
    out["fit_seconds"] = time.perf_counter()-now
    return out


def summarize(folder, packets):
    tests = [p for p in packets if p["stage"]=="test"]
    nulls = [p for p in packets if p["stage"]=="balanced"]
    rows = []
    for method in ALL:
        ends = [p["results"][method][str(STEPS)] for p in tests]
        cells = [sum(p["results"][method][str(STEPS)]["passed"] for p in tests
                     if p["n"]==n and p["h"]==h) for n in SIZES for h in FIELDS]
        balanced = sum(p["results"][method][str(STEPS)]["passed"] for p in nulls)
        means = {key:float(np.mean([e[key] for e in ends])) for key in
                 ("branch_tv", "peak_mass_tv", "shape_tv", "middle_error")}
        rows.append(dict(method=method, **means, cells=cells, balanced=balanced,
                         passes=sum(cells), qualifies=min(cells)>=2 and balanced==len(nulls)))
    by_name = {r["method"]:r for r in rows}
    if by_name["drift_mag"]["qualifies"] and not by_name["drift"]["qualifies"]:
        verdict = "加入磁化特征的漂移跨设置达标，原版未达标，支持全态重叠特征是本设置的瓶颈。"
    elif (not any(by_name[m]["qualifies"] for m in MOVING)
          and all(by_name[m]["balanced"]==len(nulls) for m in MOVING)
          and all(by_name[m]["qualifies"] for m in ("weight","reassign"))):
        verdict = "四个连续搬运设置均未跨设置达标，均衡源均通过，直接权重及离散重配达标。支持本次预算下的概率搬运瓶颈。"
    elif by_name["drift"]["qualifies"]:
        verdict = "原版漂移已能跨设置恢复两峰，本筛选未支持必须改变核或分支权重。"
    else:
        verdict = "未满足单一归因判据。需结合逐源结果、均衡对照和峰形，区分混合效应与普通优化失效。"
    save(folder/"summary.json", dict(rows=rows, verdict=verdict,
                                    rates={p["n"]:p["rates"] for p in packets if p["stage"]=="tune"}))
    lines = ["# ISING-001 · 相关自旋链两峰训练筛选", "", verdict, "",
             "误差为 12 个非均衡实例的描述性均值，单位为概率。峰形列是分别归一化后两侧 TV 的均值。"
             "四格依次为 (6,.65)、(6,.85)、(8,.65)、(8,.85)，每格三个记录种子。", "",
             "|方法|潜分支 TV|实测峰质量 TV|峰形 TV|中间质量绝对误差|各格联合通过数|均衡通过|",
             "|---|---:|---:|---:|---:|---|---:|"]
    for r in rows:
        nums = "|".join(f"{r[key]:.4f}" for key in ("branch_tv","peak_mass_tv","shape_tv","middle_error"))
        lines.append(f"|{r['method']}|{nums}|{r['cells']}|{r['balanced']}/2|")
    lines += ["", "每个源的 JSON 保存三个中途或初始检查点及终点、分峰质量、逐峰形状误差、"
              "完整 Born 直方图和半链熵。四种搬运设置采用相同的共享线性解码器、"
              "有限记录与 128 步 Adam。所有源均为经典模拟，步长仅使用开发记录选择。", ""]
    tmp = folder/"report.tmp"
    tmp.write_text("\n".join(lines), encoding="utf-8")
    tmp.replace(folder/"report.md")


def run(timing):
    folder, spec = directory()
    torch.set_num_threads(1)
    with FileLock(str(folder/"screen.lock"), timeout=0), threadpool_limits(1):
        save(folder/"manifest.json", dict(**spec, cases=paired_cases(), particles=PARTICLES,
                                        records=RECORDS, shots_per_record=COPIES, steps=STEPS))
        if timing:
            cases = [("timing", n, .75, 71000+n, .75) for n in SIZES]
        else:
            cases = paired_cases()
        files = [folder/f"{s}-{n}-{seed}.json" for s,n,_,seed,_ in cases]
        progress = Progress(0 if timing else sum(f.exists() for f in files), len(files))
        rates, packets = {}, []
        try:
            for case, f in zip(cases, files):
                stage, n, _, _, _ = case
                if f.exists() and not timing:
                    packet = json.loads(f.read_text(encoding="utf-8"))
                else:
                    packet = fit_case(case, rates.get(n, dict.fromkeys(MOVING, RATES[0])), progress)
                    if not timing:
                        save(f, packet)
                    progress.done += 1
                if stage=="tune":
                    rates[n] = packet["rates"]
                packets.append(packet)
            if timing:
                # Per length: one 8-fit tuning source plus seven 4-fit scoring sources.
                estimate = sum(8*p["prep_seconds"]+9*p["fit_seconds"] for p in packets)
                save(folder/"timing.json", dict(samples=[{k:p[k] for k in ("n","prep_seconds","fit_seconds")}
                                                        for p in packets], estimated_work_seconds=estimate))
                print(f"Training and scoring estimate {estimate:.1f}s; excludes interpreter startup. {folder}")
            else:
                summarize(folder, packets)
                print(folder/"report.md")
        except BaseException as exc:
            progress.show("Interrupted" if isinstance(exc,KeyboardInterrupt) else "Failed", final=True)
            raise
        progress.show("Timing complete" if timing else "Completed", final=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--timing", action="store_true")
    run(parser.parse_args().timing)
