"""Screen a shared two-qubit pulse library before training any generator."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import psutil
import scipy
from filelock import FileLock, Timeout
from scipy.linalg import expm
from scipy.stats import beta

import pulses as p


ROOT = Path(__file__).resolve().parent
N_TEST, FULL_SEED, PILOT_SEED = 288, 728410, 417503
ARMS = ("nearest", "multiple")


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def clock(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    return f"{minutes:02}:{seconds:02}"


class Progress:
    def __init__(self, done, total):
        self.done = self.initial = done
        self.total = total
        self.started = time.perf_counter()
        self.last = -float("inf")
        self.tty = sys.stderr.isatty()

    def show(self, stage, final=False):
        now = time.perf_counter()
        if not final and now - self.last < (0.4 if self.tty else 30):
            return
        self.last = now
        elapsed = now - self.started
        advance = self.done - self.initial
        eta = clock(elapsed * (self.total - self.done) / advance) if advance else "--:--"
        n = 14 * self.done // self.total
        line = f"[{'#' * n}{'-' * (14 - n)}] {self.done}/{self.total} {stage} | elapsed {clock(elapsed)} ETA {eta}"
        if self.tty:
            try:
                width = max(1, os.get_terminal_size(sys.stderr.fileno()).columns - 1)
            except OSError:
                width = 79
            if len(line) > width:
                line = f"{self.done}/{self.total} {stage} {clock(elapsed)} ~{eta}"
            line = "\r" + line[:width].ljust(min(width, 78))
        sys.stderr.write(line + ("\n" if final or not self.tty else ""))
        sys.stderr.flush()


def check_physics():
    c = np.array([.263, .027, 1.02])
    pulse = np.array([.2, .63, .76, .5, .22])
    sim = p.Simulator(c, np.pi / 2, p.SEARCH_SLICES, p.SEARCH_ORDER)
    matrices = sim.segments(pulse)
    # Independent sequential matrix exponentials for every perturbation.
    fid, leak = [], []
    for i, idle in enumerate(sim.idle[:, 0]):
        exact = np.eye(2, dtype=complex)
        for g, u in zip(sim.exchange[i], sim.control @ pulse):
            h = 2 * np.pi * np.array([[0, g], [g, idle - u]])
            exact = expm(-1j * sim.dt * h) @ exact
        numerical = np.eye(2, dtype=complex)
        for block in matrices[i]:
            numerical = block @ numerical
        np.testing.assert_allclose(numerical, exact, atol=2e-13, rtol=0)
        np.testing.assert_allclose(exact.conj().T @ exact, np.eye(2), atol=2e-13)
        logical = np.diag([1., 1., 1., exact[0, 0]])
        target = np.diag([1., 1., 1., 1j])
        fid.append((np.trace(logical.conj().T @ logical).real +
                    abs(np.trace(target.conj().T @ logical))**2) / 20)
        leak.append(abs(exact[1, 0])**2)
    np.testing.assert_allclose(sim.metrics(pulse), [1 - sim.weights @ fid, sim.weights @ leak],
                               atol=2e-13, rtol=0)


def interval(wins, losses, n):
    # Simultaneous exact binomial bounds on the two discordance probabilities.
    def bounds(k):
        tail = .05 / 4
        return (0. if k == 0 else beta.ppf(tail, k, n - k + 1),
                1. if k == n else beta.ppf(1 - tail, k + 1, n - k))
    lo_w, hi_w = bounds(wins)
    lo_l, hi_l = bounds(losses)
    return float(lo_w - hi_l), float(hi_w - lo_l)


def compare(conditions, mesh, limits=(p.INFIDELITY_LIMIT, p.LEAKAGE_LIMIT)):
    passed = np.array([[np.all(np.array(c[a]["audit"][mesh]) <= limits) for a in ARMS]
                       for c in conditions])
    wins = int(np.sum(passed[:, 1] & ~passed[:, 0]))
    losses = int(np.sum(passed[:, 0] & ~passed[:, 1]))
    n = len(conditions)
    lo, hi = interval(wins, losses, n)
    return dict(n=n, nearest=int(passed[:, 0].sum()), multiple=int(passed[:, 1].sum()),
                both=int(np.all(passed, axis=1).sum()), neither=int((~passed).all(axis=1).sum()),
                wins=wins, losses=losses, delta=(wins-losses)/n, lo=lo, hi=hi)


def verdict(stats):
    if stats["delta"] >= .10 and stats["lo"] > 0:
        return "达到继续门槛，可准备漂移与强基线的独立正式比较。"
    if stats["hi"] < .10:
        return "区间上界低于 10 个百分点，本设置停止扩展。"
    return "证据未定，暂缓正式生成模型比较。"


def report(folder, mode, anchors, conditions):
    summary = compare(conditions, -1)
    coarse = compare(conditions, 0)
    strict = compare(conditions, -1, (.001, .002))
    delta = summary["delta"]
    stable = verdict(summary) == verdict(coarse)
    decision = verdict(summary) if stable else "两种审核网格改变投入判断，须先检查数值误差。"
    if mode == "timing":
        decision = "计时样本仅用于验证实现、可达性与运行成本。"
    search_count = sum(c[a]["calls"] for c in conditions for a in ARMS)
    library_count = sum(x["calls"] for x in anchors)
    audit_count = len(conditions) * len(ARMS) * len(p.AUDIT_SLICES) * p.AUDIT_ORDER**2
    rss = max(x["peak_mib"] for x in [*anchors, *conditions])
    resource = dict(library_seconds=sum(x["seconds"] for x in anchors),
                    paired_seconds=sum(x["seconds"] for x in conditions), peak_mib=rss,
                    library_propagations=library_count * p.SEARCH_ORDER**2,
                    search_propagations=search_count * p.SEARCH_ORDER**2, audit_propagations=audit_count)
    flips = sum((np.asarray(c[a]["audit"][0]) <= [p.INFIDELITY_LIMIT, p.LEAKAGE_LIMIT]).all()
                != c[a]["passed"] for c in conditions for a in ARMS)
    text = [f"# 双比特门控制脉冲{'计时预检' if mode == 'timing' else '配对筛选'}",
            f"共 {len(conditions)} 个独立留出校准条件。"
            + ("计时统一使用 3π/4。" if mode == "timing" else "每个条件独立随机指定一个门角度。")
            + "主门槛为平均门保真度 ≥99.75% 且从 |11⟩ 出发的平均泄漏 ≤0.5%。",
            f"邻近脉冲精调通过 {summary['nearest']} 个，四候选通过 {summary['multiple']} 个。"
            f"仅四候选通过 {summary['wins']} 个，仅单起点通过 {summary['losses']} 个，"
            f"均通过 {summary['both']} 个，均未通过 {summary['neither']} 个。",
            f"四候选净增 {summary['wins']-summary['losses']:+d} 个，成功率差 {100*delta:+.2f} 个百分点，"
            f"配对保守 95% 区间 [{100*summary['lo']:.2f}, {100*summary['hi']:.2f}]。{decision}",
            f"最终审核采用 512 段传播，256 段复核有 {flips} 项单方法判定改变。"
            f"256 段成功率差 {100*coarse['delta']:+.2f} 个百分点。",
            f"严格门槛（99.9%、0.2%）下，单起点 {strict['nearest']}/{strict['n']}、"
            f"四候选 {strict['multiple']}/{strict['n']}，净差 {100*strict['delta']:+.2f} 个百分点。",
            "|目标相位|条件数|单起点通过|四候选通过|四候选独有|单起点独有|\n|---|---:|---:|---:|---:|---:|"]
    for i, angle in enumerate(("π/2", "3π/4", "π")):
        subset = [c for c in conditions if c["angle"] == i]
        if subset:
            s = compare(subset, -1)
            text[-1] += f"\n|{angle}|{len(subset)}|{s['nearest']}|{s['multiple']}|{s['wins']}|{s['losses']}|"
    text += [f"共享参考库 {resource['library_propagations']:,} 次传播，两个方案在线搜索合计 "
             f"{resource['search_propagations']:,} 次，独立审核 {audit_count:,} 次。审核网格更细。"
             f"单进程实测任务耗时合计：建库 {resource['library_seconds']:.1f} 秒，"
             f"配对搜索及审核 {resource['paired_seconds']:.1f} 秒，峰值内存 {rss:.0f} MiB。"]
    (folder/"report.md").write_text("\n\n".join(text) + "\n", encoding="utf-8")
    save(folder/"summary.json", dict(result=summary, coarse=coarse, strict=strict, resource=resource,
                                     audit_flips=int(flips), decision=decision))
    with (folder/"conditions.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["condition", "angle_rad", "idle_GHz", "coupling_GHz", "gain", "arm", "calls",
                         "start_selected", "mean_infidelity", "mean_leakage_11", "passed"])
        for c in conditions:
            for a in ARMS:
                value = c[a]
                writer.writerow([c["index"], p.ANGLES[c["angle"]], *c["calibration"], a, value["calls"],
                                 value["winner"], *value["audit"][-1], int(value["passed"])])
    return resource


def execute(mode):
    check_physics()
    pilot = mode == "timing"
    grid = p.reference_grid()
    anchor_indices = (0, 5, 6, 11, 12, 17) if pilot else range(len(grid))
    angles = (1,) if pilot else range(len(p.ANGLES))
    n = 12 if pilot else N_TEST
    seed = PILOT_SEED if pilot else FULL_SEED
    calibrations = p.calibrations(seed, n)
    angle_ids = (np.full(n, 1) if pilot else
                 np.random.default_rng([seed, 441]).integers(0, len(p.ANGLES), n))
    if np.any(np.all(calibrations[:, None] == grid[None, :], axis=-1)):
        raise RuntimeError("Test calibration duplicated a reference anchor")
    ref_jobs = [(a, i) for a in angles for i in anchor_indices]
    digest = hashlib.sha256(Path(__file__).read_bytes() + (ROOT/"pulses.py").read_bytes() +
                            str((np.__version__, scipy.__version__)).encode()).hexdigest()[:10]
    folder = ROOT/"results"/f"{mode}-{digest}"
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(str(folder/"active.lock"), timeout=0):
        rows = []
        library = {a: [] for a in angles}
        anchor_paths = [folder/f"anchor-{a}-{i:02}.json" for a, i in ref_jobs]
        test_paths = [folder/f"paired-{i:03}.json" for i in range(n)]
        done = sum(path.exists() for path in anchor_paths + test_paths)
        progress = Progress(done, len(ref_jobs) + n)
        def record(path, work):
            if path.exists():
                return read(path)
            start = time.perf_counter()
            data = work()
            data["seconds"] = time.perf_counter() - start
            mem = psutil.Process().memory_info()
            data["peak_mib"] = max(mem.rss, getattr(mem, "peak_wset", 0)) / 2**20
            save(path, data)
            progress.done += 1
            return data
        try:
            progress.show("reference library")
            for (a, i), path in zip(ref_jobs, anchor_paths):
                library[a].append(record(path, lambda: p.train_anchor(grid[i], a, i)))
                progress.show("reference library")
            for i, (cal, a, path) in enumerate(zip(calibrations, angle_ids, test_paths)):
                def pair():
                    starts = p.choose_starts(cal, library[a])
                    return dict(index=i, calibration=cal.tolist(), angle=int(a),
                                starts=[x.tolist() for x in starts],
                                nearest=p.run_arm(cal, a, starts[:1]), multiple=p.run_arm(cal, a, starts))
                rows.append(record(path, pair))
                progress.show("paired holdouts")
            anchors = [x for group in library.values() for x in group]
            resource = report(folder, mode, anchors, rows)
            progress.show("completed", final=True)
        except BaseException:
            progress.show("interrupted or failed", final=True)
            raise
    print(folder/"report.md", flush=True)
    if pilot:
        estimate = resource["library_seconds"] * 54 / len(ref_jobs) + resource["paired_seconds"] * N_TEST / n
        print(f"Projected full single-worker compute: {estimate:.1f} s, peak {resource['peak_mib']:.0f} MiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("timing", "screen"), default="screen")
    try:
        execute(parser.parse_args().mode)
    except Timeout:
        sys.exit("Another instance is already writing this run.")
    except KeyboardInterrupt:
        sys.exit(130)
