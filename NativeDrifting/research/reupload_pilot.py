"""NATIVE-015: paired development pilot. Run from the NativeDrifting root."""
import argparse
from itertools import product
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tempfile
import time

import shared_comparison as old  # fixes BLAS threads before importing NumPy
import numpy as np
from scipy.stats import t

from shared_circuits import CELLS, Student
from shared_scoring import teacher_for
from reupload import Reupload, energy, train

io = old.io
SPEC = io.read(io.ROOT / "research/protocols/NATIVE-015.json")
SCALE = np.pi * SPEC["encoding_half_width_pi"]
CELLS_SELECTED = SPEC["cells"]
CAPS = SPEC["caps"]
NAMES = {4: "单比特相位", 5: "双比特连续 Ising", 0: "双比特固定 Ising"}
ARMS = {("shared", "qdm"): "A", ("shared", "ot"): "OT", ("branch", "ot"): "branchOT"}
KS = (4, 8)
PANEL = SPEC["panel"]
BASE = io.ROOT / "runs" / SPEC["card"]


def inputs():
    src = io.ROOT / "runs/NATIVE-014" / SPEC["ancestor"][:16]
    meta = io.read(src / "manifest.json")
    lock = io.read(src / "configuration-lock.json")
    cfg = io.read(io.ROOT / old.SPEC)
    if (meta != old.manifest() or io.digest(io.canonical(meta)) != SPEC["ancestor"]
            or io.digest(io.canonical(lock)) != SPEC["lock_digest"]
            or cfg["seeds"]["variance"] != SPEC["seed"]):
        raise ValueError("NATIVE-014 sources, environment, seed or configuration changed")
    sig = io.digest(io.canonical([SPEC["ancestor"], lock]))
    files = {name: io.digest((io.ROOT / name).read_bytes())
             for name in [SPEC["entry"], *SPEC["inputs"]]}
    receipts, jobs = {}, {}
    for i, r, c in product(range(SPEC["instances"]), range(SPEC["replicas"]), CELLS_SELECTED):
        key = f"c{c}-t{i:03}-r{r}"
        jobs[key] = dict(key=key, seed=[SPEC["seed"], c, i, r], old={str(x): {} for x in CAPS})
    for j in old.build_jobs(cfg, "variance", SPEC["instances"], SPEC["replicas"], lock):
        label = ARMS.get((j.arch, j.rule))
        if j.cell not in CELLS_SELECTED or not label:
            continue
        rec = old.read_receipt(src / "variance" / (j.key+".json"), sig, j)
        if (rec["config"] != list(j.config) or j.panel != PANEL
                or label == "A" and rec["config"] != SPEC["configs"][str(j.cell)]):
            raise ValueError(f"Configuration mismatch for {j.key}")
        receipts[j.key] = io.digest(io.canonical(rec))
        job = jobs[f"c{j.cell}-t{j.instance:03}-r{j.replica}"]
        for limit in CAPS:
            point = [p for p in rec["curve"] if p["paid"]["inverse"] <= limit][-1]
            entry = dict(key=j.key, budget=point["budget"], paid=point["paid"],
                         panels=[p["energy"] for p in point["scores"]])
            if label == "A":
                entry["weights"] = point["weights"]
            elif point["budget"] != limit:
                raise ValueError(f"Unaligned archived OT panel for {j.key}")
            job["old"][str(limit)][label+str(j.k)] = entry
    if any(len(a) != 6 for job in jobs.values() for a in job["old"].values()):
        raise ValueError("Incomplete archive")
    manifest = dict(card=SPEC["card"], split=SPEC["split"], files=files,
                    ancestor=SPEC["ancestor"], variance=sig, receipts=receipts)
    return list(jobs.values()), manifest


def cuts(job):
    return sorted(set(CAPS + [a[f"A{k}"]["paid"]["inverse"] for a in job["old"].values() for k in KS]))


def evaluate(job):
    seed = job["seed"]
    c = seed[1]
    teacher = teacher_for(*seed[:3])
    start = time.perf_counter()
    run = train(teacher, seed, SPEC["configs"][str(c)], SCALE, cuts(job))
    trained = time.perf_counter()
    scores = {}
    for limit in CAPS:
        cap = str(limit)
        saved = job["old"][cap]
        cache = {}

        def from_c(bound):
            angles = run["curve"][str(bound)]["theta"]
            if tuple(angles) not in cache:
                cache[tuple(angles)] = energy(seed, limit, PANEL, Reupload(teacher.n, angles, SCALE))
            return cache[tuple(angles)]

        score = {"C": from_c(limit)}
        for k in KS:
            prev = saved[f"A{k}"]
            weights = np.array(prev["weights"])
            a = Student("shared", weights, teacher.n)
            a.weights = weights  # archived W already includes the orthogonal change of coordinates
            score[f"A{k}"] = energy(seed, limit, PANEL, a)
            score[f"matched{k}"] = from_c(prev["paid"]["inverse"])
            for prefix in ("OT", "branchOT"):
                score[f"{prefix}{k}"] = saved[f"{prefix}{k}"]["panels"]
        scores[cap] = score
    init_score = energy(seed, CAPS[-1], PANEL, Reupload(teacher.n, run["initial"], SCALE))
    result = dict(key=job["key"], seed=seed, scores=scores, initial_panels=init_score, **run)
    return result, dict(train=trained-start, score=time.perf_counter()-trained)


def validate(job, obj):
    if obj["seed"] != job["seed"] or obj["key"] != job["key"]:
        raise ValueError("Mismatched pairing")
    n = CELLS[job["seed"][1]][1]
    curve = obj["curve"]
    if sorted(map(int, curve)) != cuts(job) or sorted(map(int, obj["scores"])) != CAPS:
        raise ValueError("Missing cutoff")
    if obj["executed"]["inverse"] != CAPS[-1]:
        raise ValueError("Training stopped early")
    last, steps = 0, 0
    for bound in cuts(job) + [None]:
        if bound is None:
            b, bound = obj["executed"], CAPS[-1]
        else:
            pt = curve[str(bound)]
            b = pt["paid"]
            if len(pt["theta"]) != 2*(3*n-1) or pt["updates"] < steps:
                raise ValueError("Invalid model")
            steps = pt["updates"]
        p, q, total = b["teacher"], b["student"], b["inverse"]
        if not (min(p, q) >= 0 and p+q == total and last <= total <= bound and b["max_replay"] <= 128
                and b["student_cx"] == 4*(n-1)*(q+total) and b["teacher_cx"] == 16*(n-1)*p
                and b["bell_cx"] == 2*n*total and b["encoding_gates"] == 2*n*(q+total)):
            raise ValueError("Invalid device bill")
        last = total
    for cap, s in obj["scores"].items():
        if (set(s) != {"C", *job["old"][cap], "matched4", "matched8"}
                or any(len(v) != 2 for v in s.values())):
            raise ValueError("Missing score panels")
        for label in ("OT4", "OT8", "branchOT4", "branchOT8"):
            if s[label] != job["old"][cap][label]["panels"]:
                raise ValueError("OT score mismatch")
    io.canonical(obj)  # also reject NaN or infinity


def read_job(folder, signature, job):
    data = io.read(folder / (job["key"] + ".json"))
    body = data["body"]
    if body["signature"] != signature or io.digest(io.canonical(body)) != data["sha256"]:
        raise ValueError(f"Receipt mismatch for {job['key']}")
    validate(job, body["result"])
    return body["result"]


def execute(args):
    job, folder, signature = args
    result, times = evaluate(job)
    validate(job, result)
    body = dict(signature=signature, result=result)
    path = folder / (job["key"] + ".json")
    io.publish(path, dict(body=body, sha256=io.digest(io.canonical(body))))
    return job["key"], dict(**times, bytes=path.stat().st_size)


def collect(jobs, folder, sig, workers, stage):
    start = previous = time.monotonic()
    tty = sys.stderr.isatty()
    done = resumed = 0
    times = {}
    work_start = start

    def show(label, force=False, final=False):
        nonlocal previous
        now = time.monotonic()
        if not force and now-previous < (.5 if tty else 30):
            return
        previous = now
        eta = ""
        if resumed < done < len(jobs) and times:
            eta = f"  ETA {(now-work_start)*(len(jobs)-done)/(done-resumed):.1f}s"
        line = f"{stage} {label}  {done}/{len(jobs)}  elapsed {now-start:.1f}s{eta}"
        print(("\r"+line.ljust(100)) if tty else line, file=sys.stderr,
              end="\n" if final or not tty else "", flush=True)

    try:
        todo = []
        show("checking", True)
        for job in jobs:
            if stage == "verify" or (folder / (job["key"]+".json")).exists():
                read_job(folder, sig, job)
                done += 1
            else:
                todo.append((job, folder, sig))
            show("checking")
        resumed = done
        work_start = time.monotonic()
        if todo:
            show("training + scoring", True)
            with mp.get_context("spawn").Pool(min(workers, len(todo))) as pool:
                stream = pool.imap_unordered(execute, todo)
                while done < len(jobs):
                    try:
                        key, stats = stream.next(timeout=.5)
                        times[key] = stats
                        done += 1
                    except mp.TimeoutError:
                        pass
                    show("training + scoring")
        rows = [read_job(folder, sig, job) for job in jobs]
        show("verified", True, True)
        return rows, times, time.monotonic()-start
    except BaseException:
        show("interrupted/failed", True, True)
        raise



def paired(delta):
    mean = float(delta.mean())
    half = float(t.ppf(.975, len(delta)-1) * delta.std(ddof=1)/np.sqrt(len(delta)))
    return dict(mean=mean, ci=[mean-half, mean+half], wins=int((delta < 0).sum()),
                by_teacher=delta.tolist(), crosses_margin=bool(mean-half <= SPEC["margin"] <= mean+half))


def summary(jobs, results):
    groups = []
    for c in CELLS_SELECTED:
        group = [(j, row) for j, row in zip(jobs, results, strict=True) if j["seed"][1] == c]
        if len(group) != SPEC["instances"] * SPEC["replicas"]:
            raise ValueError("Incomplete teacher blocks")
        for limit in CAPS:
            cap = str(limit)
            records, usage = [], []
            for j, row in group:
                scores = {a: np.mean(v) for a, v in row["scores"][cap].items()}
                used = {"C": row["curve"][cap]["paid"]["inverse"]}
                for key, ref in j["old"][cap].items():
                    used[key] = ref["paid"]["inverse"]
                    if key.startswith("A"):
                        used["matched"+key[1:]] = row["curve"][str(used[key])]["paid"]["inverse"]
                for key in ("A", "OT", "branchOT", "matched"):
                    for v in (scores, used):
                        v[key] = np.mean([v[key+str(k)] for k in KS])
                records.append(scores)
                usage.append(used)
            # jobs are ordered by instance then replica within each cell
            blocks = {key: np.array([v[key] for v in records]).reshape(SPEC["instances"], -1).mean(axis=1)
                      for key in records[0]}
            compare = {key: paired(blocks["C"] - blocks[key])
                       for key in blocks if key != "C" and not key.startswith("matched")}
            compare["matched_A"] = paired(blocks["matched"] - blocks["A"])
            groups.append(dict(cell=c, cap=limit, means={k: float(v.mean()) for k, v in blocks.items()},
                               reads={k: float(np.mean([u[k] for u in usage])) for k in usage[0]},
                               initial_high=float(np.mean([row["initial_panels"] for _, row in group])),
                               contrasts=compare))
    num_ok = sum(g["contrasts"]["A"]["mean"] <= SPEC["margin"] for g in groups
                 if g["cap"] == CAPS[-1] and g["cell"] in (4, 5))
    fields = ("teacher", "student", "inverse", "teacher_cx", "student_cx", "bell_cx", "encoding_gates", "rejected")
    bill = {k: sum(row["executed"][k] for row in results) for k in fields}
    bill["handles"] = np.sum([row["executed"]["handles"] for row in results], axis=0).tolist()
    bill["max_replay"] = max(row["executed"]["max_replay"] for row in results)
    return dict(groups=groups, trajectories=len(results), executed=bill, continuous_within_margin=num_ok)


def report(data, sig):
    b = data["executed"]
    verdict = ["两项连续任务均超出门槛，暂停扩量，先诊断编码和优化。",
               "一项连续任务超出门槛，先做针对性诊断。",
               "两项连续任务点估计均在门槛内，值得扩大验证。"][data["continuous_within_margin"]]
    lines = ["# NATIVE-015 · 方案 C 开发初筛", "", verdict,
             "", f"运行 {sig[:16]}，共 {data['trajectories']} 条 C＋QDM 训练。每格 8 位旧校准教师，每位两种子。"
             "归一化能量误差越低越好。A 与分支各自等权平均 K=4、8。差值均为 C 减基线，"
             "方括号为教师级描述性 95% t 区间，未做多重校正。初筛不作独立确认或等效性结论。", "",
             "| 任务 | 总读数上限 | C＋QDM | A＋QDM | A＋OT | 分支 OT | C 减 A＋QDM [区间] | 胜数 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for g in data["groups"]:
        a = g["contrasts"]["A"]
        vals = [g["means"][k] for k in ("C", "A", "OT", "branchOT")]
        scores = " | ".join(f"**{v:.4f}**" if v == min(vals) else f"{v:.4f}" for v in vals)
        lines.append(f"| {NAMES[g['cell']]} | {g['cap']:,} | {scores} | {a['mean']:+.4f} "
                     f"[{a['ci'][0]:+.4f}, {a['ci'][1]:+.4f}] | {a['wins']}/8 |")
    lines.extend(["", "## 用量敏感性", "",
                  "A＋QDM 取上限内最后的旧模型，重算同面板误差。另将 C 截到每份 A 存档的实际用量以内。"
                  "以下为每个模型平均用量。未完成的尾批计入总账。初始误差只用高预算面板。", "",
                  "| 任务 | 上限 | C 初始 | C 读数 | A 读数 | 截短 C 读数 | 截短 C 减 A | 观察 |",
                  "|---|---:|---:|---:|---:|---:|---:|---|"])
    low = {}
    for g in data["groups"]:
        c, r = g["cell"], g["reads"]
        a, m = (g["contrasts"][k] for k in ("A", "matched_A"))
        flags = []
        if a["mean"] < -SPEC["margin"]:
            flags.append("优先验证")
        if a["crosses_margin"]:
            flags.append("区间跨 +0.02")
        if any((a["mean"]-v)*(m["mean"]-v) < 0 for v in (0, SPEC["margin"], -SPEC["margin"])):
            flags.append("用量改变判断")
        if c in low and a["mean"]*low[c] < 0:
            flags.append("高低预算方向反转")
        low[c] = a["mean"]
        init = f"{g['initial_high']:.4f}" if g["cap"] == CAPS[-1] else "—"
        lines.append(f"| {NAMES[c]} | {g['cap']:,} | {init} | {r['C']:,.0f} | {r['A']:,.0f} | "
                     f"{r['matched']:,.0f} | {m['mean']:+.4f} | {'、'.join(flags) or '—'} |")
    lines.extend(["", "## 资源和证据边界", "",
                  f"有限读数模拟共 {b['inverse']:,} 次，教师正向 {b['teacher']:,}，学生正向 {b['student']:,}，"
                  f"学生逆 {b['inverse']:,}。新句柄分别为 {b['handles'][0]:,}、{b['handles'][1]:,}，"
                  f"教师重放峰值 {b['max_replay']}，拒绝 {b['rejected']:,}。"
                  f"教师、学生、Bell 逻辑 CX 分别为 {b['teacher_cx']:,}、{b['student_cx']:,}、{b['bell_cx']:,}。"
                  f"学生编码旋转共 {b['encoding_gates']:,} 个，按合并前计。", "",
                  "部署时每次用 2n 个编码门，4(n−1) 个逻辑 CX。单比特、双比特的 C 分别有 4、10 个可训练参数，"
                  "A 各有 4 倍或 8 倍参数。C 的额外编码、输入维度、初始化与 A 有差异。"
                  "每档两组 1,024 事件，模拟器真值仅用于出样、自检与独立评分。"
                  "分容量和逐教师配对差见 [机器汇总](summary.json)。", ""])
    return "\n".join(lines)


def save_report(path, value, verify):
    if path.exists() or verify:
        if path.read_text(encoding="utf-8") != value:
            raise ValueError("Report mismatch")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as stream:
        stream.write(value)
    os.replace(stream.name, path)


def checks(jobs):
    from distill_circuits import Y, Z, circuit, tensor
    from shared_circuits import rng_for
    from shared_training import bell_success
    seed = SPEC["check_seed"]
    for n in (1, 2):
        rng = rng_for(seed, n)
        theta = rng_for(seed, n, 1).normal(size=2*(3*n-1))
        gen = Reupload(n, theta, SCALE)
        encoded = gen.encode(rng, 5)
        x = (2*rng_for(seed, n).random((5, 3))[:, :n]-1)*SCALE
        a, b = np.split(theta, 2)

        def rotations(axis, row):
            return tensor([np.cos(v/2)*np.eye(2)-1j*np.sin(v/2)*axis for v in row])

        expected = [circuit(b, n) @ rotations(Z, row) @ circuit(a, n) @ rotations(Y, row) for row in x]
        np.testing.assert_allclose(gen.evaluate(encoded, theta), expected, rtol=0, atol=2e-14)
        source = gen.draw(rng, 5)

        def prob(th):
            return bell_success(gen.evaluate(encoded, th), source, False)

        for col in np.eye(len(theta)):
            shift = col*np.pi/2
            grad = (prob(theta+shift)-prob(theta-shift))/2
            fd = (prob(theta+1e-5*col)-prob(theta-1e-5*col))/2e-5
            np.testing.assert_allclose(grad, fd, atol=1e-8)
        # RX(-pi/2) cancels the two encodings; RX(+pi/2) doubles them.
        for sign in (-1, 1):
            angles = np.zeros_like(theta)
            angles[:n] = sign*np.pi/2
            u = gen.evaluate(encoded, angles)
            pair = bell_success(u[:1], u[1:2], False)[0]
            exact = 1. if sign < 0 else np.prod(np.cos(x[1]-x[0])**2)
            np.testing.assert_allclose(pair, exact, atol=2e-14, rtol=0)
            if sign == 1 and pair > .999:
                raise ValueError("Internal geometry did not change")
    for c in CELLS_SELECTED:
        key = (seed, c, 0, 0)
        teacher = teacher_for(*key[:3])
        cfg = SPEC["configs"][str(c)]
        trial = train(teacher, key, cfg, SCALE, [1, 4096, 8192])
        if (trial["curve"]["1"]["updates"] or trial["executed"]["inverse"] != 8192
                or trial["curve"]["8192"]["updates"] == 0):
            raise ValueError("Partial batch accounting failed")
        shorter = train(teacher, key, cfg, SCALE, [4096])
        if shorter["curve"]["4096"] != trial["curve"]["4096"]:
            raise ValueError("Cutoff is sensitive to later updates")
        job = next(j for j in jobs if j["seed"][1] == c)
        ref = job["old"][str(CAPS[-1])]["A4"]
        w = np.array(ref["weights"])
        a = Student("shared", w, teacher.n)
        a.weights = w
        panels = energy(job["seed"], ref["budget"], PANEL, a)
        np.testing.assert_allclose(panels, ref["panels"], rtol=0, atol=2e-13)
    print("Checks passed: circuit, pair geometry, shift, cutoff, replay and archived scores.", flush=True)



def timing(jobs, sig, workers, prep):
    # Timing rows use disjoint teachers, have no scientific scores and never enter the pilot.
    sample = []
    for job in jobs:
        _, c, i, r = job["seed"]
        if i < 2 and r == 0:
            sample.append(dict(job, seed=[SPEC["timing_seed"], c, i, r]))
    with tempfile.TemporaryDirectory(dir=io.ROOT / "runs") as tmp:
        folder = Path(tmp)
        rows, stats, elapsed = collect(sample, folder, sig, workers, "timing")
        recovered, extra, _ = collect(sample, folder, sig, workers, "resume-test")
        if rows != recovered or extra:
            raise ValueError("Recovery unexpectedly ran training")
        # Verify rejection of a tampered signature without changing a stored receipt.
        try:
            read_job(folder, sig+"!", sample[0])
        except ValueError:
            pass
        else:
            raise ValueError("Invalid signature accepted")
    count = len(jobs)
    # Estimate the tail with actual worker runtimes and one pool startup.
    durations = [stats[j["key"]]["train"]+stats[j["key"]]["score"] for j in sample]

    def makespan(units):
        slots = [0.] * min(workers, len(sample))
        for duration in units:
            slots[slots.index(min(slots))] += duration
        return max(slots)

    overhead = max(0., elapsed-makespan(durations))
    factor = count//len(sample)
    measured = dict(signature=sig, workers=workers, timing_seed=SPEC["timing_seed"],
                    sample_seconds=elapsed, preflight_seconds=prep, samples=stats,
                    pilot_trajectories=count, reads_per_trajectory=CAPS[-1],
                    timing_reads=sum(row["executed"]["inverse"] for row in rows),
                    checked_resume=True,
                    estimated_compute_seconds=sum(durations)*factor,
                    estimated_wall_seconds=prep+overhead+makespan(durations*factor),
                    repeated_batch_seconds=prep+elapsed*factor,
                    estimated_receipt_bytes=sum(s["bytes"] for s in stats.values())*factor,
                    estimated_teacher_reads=int(sum(row["executed"]["teacher"] for row in rows)*factor))
    path = io.ROOT / "research/notes/NATIVE-015-timing.json"
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(io.canonical(measured))
    os.replace(stream.name, path)
    print(measured)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "time", "run", "verify"))
    parser.add_argument("--workers", type=int, default=SPEC["workers"])
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    start = time.monotonic()
    jobs, manifest = inputs()
    sig = io.digest(io.canonical(manifest))
    folder = BASE / sig[:16]
    prep = time.monotonic()-start
    print(f"Archive checked: {len(manifest['receipts'])} receipts in {prep:.1f}s. Signature {sig[:16]}.",
          flush=True)
    if args.action == "check":
        checks(jobs)
        return
    if args.action == "time":
        timing(jobs, sig, args.workers, prep)
        return
    verify = args.action == "verify"

    def publish(name, value):
        if not verify:
            io.publish(folder/name, value)
        if io.read(folder/name) != value:
            raise ValueError(f"{name} mismatch")

    if not verify:
        folder.mkdir(parents=True, exist_ok=True)
    publish("manifest.json", manifest)
    rows, _, _ = collect(jobs, folder, sig, args.workers, args.action)
    data = dict(signature=sig, split=SPEC["split"], **summary(jobs, rows))
    publish("summary.json", data)
    save_report(folder/"comparison.md", report(data, sig), verify)
    print(f"Complete. {len(rows)} trajectories. Elapsed {time.monotonic()-start:.1f}s. {folder/'comparison.md'}")


if __name__ == "__main__":
    main()
