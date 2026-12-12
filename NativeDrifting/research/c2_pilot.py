"""Paired C2 full and reduced development pilot, NATIVE-016."""
import argparse
import importlib.util
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tempfile
import time

import reupload_pilot as prior
import numpy as np
from c2 import C2, diagnose, initialize, names, train
from reupload import energy
from shared_circuits import CELLS, rng_for
from shared_scoring import teacher_for
from shared_training import bell_success

io = prior.io
SPEC = io.read(io.ROOT/"research/protocols/NATIVE-016.json")
CAPS = SPEC["caps"]
ARMS = SPEC["variants"]
NAMES = prior.NAMES
SIZE = SPEC["instances"]
REP = SPEC["replicas"]
KAPPA = SPEC["kappa"]
CONFIG = prior.SPEC["configs"]
BASE = io.ROOT/"runs"/SPEC["card"]


def inputs():
    prior_jobs, old = prior.inputs()
    parent = io.digest(io.canonical(old))
    saved = prior.BASE/parent[:16]
    if (parent != SPEC["parent"] or io.read(saved/"manifest.json") != old or
            any(SPEC[k] != prior.SPEC[k] for k in ("instances", "seed", "replicas", "cells", "caps", "margin"))):
        raise ValueError("NATIVE-015 inputs changed")
    files = {f: io.digest((io.ROOT/f).read_bytes()) for f in [SPEC["entry"], *SPEC["inputs"]]}
    jobs, previous, hashes = [], {}, {}
    for j in prior_jobs:
        key = j["key"]
        row = prior.read_job(saved, parent, j)
        hashes[key] = io.digest(io.canonical(row))
        previous[key] = row
        for variant in ARMS:
            jobs.append(dict(key=key+"-"+variant, seed=j["seed"], variant=variant,
                             cuts=prior.cuts(j), bounds={cap: [a[f"A{k}"]["paid"]["inverse"]
                                                            for k in prior.KS] for cap, a in j["old"].items()}))
    if prior.summary(prior_jobs, list(previous.values())) != {
            k: v for k, v in io.read(saved/"summary.json").items() if k not in ("split", "signature")}:
        raise ValueError("Cannot reconstruct NATIVE-015")
    meta = dict(card=SPEC["card"], split=SPEC["split"], files=files, parent=parent, receipts=hashes)
    return jobs, previous, meta


def evaluate(job):
    seed, variant = job["seed"], job["variant"]
    teacher = teacher_for(*seed[:3])
    start = time.perf_counter()
    run = train(teacher, seed, variant, SPEC, CONFIG[str(seed[1])], job["cuts"])
    trained = time.perf_counter()

    def model(theta):
        return C2(teacher.n, variant, theta, KAPPA)

    initial = model(run["initial"])
    scores = {}
    for limit in CAPS:
        cap = str(limit)
        cache = {}
        for bound in [limit, *job["bounds"][cap]]:
            theta = run["curve"][str(bound)]["theta"]
            if tuple(theta) not in cache:
                cache[tuple(theta)] = energy(seed, limit, prior.PANEL, model(theta))
            scores.setdefault(cap, {})[str(bound)] = cache[tuple(theta)]
    init_panels = energy(seed, CAPS[-1], prior.PANEL, initial)
    scored = time.perf_counter()
    diagnostics = dict(initial=diagnose(initial, SPEC),
                       final=diagnose(model(run["curve"][str(CAPS[-1])]["theta"]), SPEC))
    obj = dict(key=job["key"], seed=seed, variant=variant, labels=list(initial.labels),
               scores=scores, initial_panels=init_panels, diagnostics=diagnostics, **run)
    return obj, dict(train=trained-start, score=scored-trained, diagnostics=time.perf_counter()-scored)


def validate(job, obj):
    n, arm = CELLS[job["seed"][1]][1], job["variant"]
    labels = names(n, arm)
    if (any(obj[k] != job[k] for k in ("key", "seed", "variant")) or tuple(obj["labels"]) != labels or
            obj["initial"] != initialize(n, job["seed"], arm, SPEC).tolist() or
            sorted(map(int, obj["curve"])) != job["cuts"] or sorted(map(int, obj["scores"])) != CAPS):
        raise ValueError("Pair or cutoff mismatch")
    if obj["executed"]["inverse"] != CAPS[-1] or len(obj["initial_panels"]) != 2:
        raise ValueError("Incomplete training")
    for cap, rows in obj["scores"].items():
        if set(map(int, rows)) != {int(cap), *job["bounds"][cap]} or any(len(v) != 2 for v in rows.values()):
            raise ValueError("Incomplete scoring")
    gates = 1 if arm == "lean" and n == 1 else 3*n
    last, updates = 0, 0
    for limit in job["cuts"]+[None]:
        if limit is None:
            b, limit = obj["executed"], CAPS[-1]
        else:
            point = obj["curve"][str(limit)]
            b = point["paid"]
            if (len(point["theta"]) != len(labels) or point["updates"] < updates
                    or gates == 1 and point["theta"][1] < 0):
                raise ValueError("Invalid parameters")
            updates = point["updates"]
        p, q, inv = b["teacher"], b["student"], b["inverse"]
        if not (min(p, q) >= 0 and last <= inv <= limit and inv == p+q and b["max_replay"] <= 128
                and b["teacher_cx"] == 16*(n-1)*p and b["student_cx"] == 4*(n-1)*(q+inv)
                and b["bell_cx"] == 2*n*inv and b["encoding_gates"] == gates*(q+inv)):
            raise ValueError("Invalid execution bill")
        last = inv
    for tag in ("initial", "final"):
        for key in ("mean", "pair"):
            rec = obj["diagnostics"][tag][key]
            vals = np.array(rec["values"])
            if len(vals) != len(labels) or rec["rank"] != int(sum(vals > SPEC["rank_rtol"]*vals[0])):
                raise ValueError("Bad diagnostic")
    io.canonical(obj)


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
            show("train + score + rank", True)
            with mp.get_context("spawn").Pool(min(workers, len(todo))) as pool:
                stream = pool.imap_unordered(execute, todo)
                while done < len(jobs):
                    try:
                        key, stats = stream.next(timeout=.5)
                        times[key] = stats
                        done += 1
                    except mp.TimeoutError:
                        pass
                    show("train + score + rank")
        rows = [read_job(folder, sig, job) for job in jobs]
        show("verified", True, True)
        return rows, times, time.monotonic()-start
    except BaseException:
        show("interrupted/failed", True, True)
        raise




def summary(jobs, previous, rows):
    results = {r["key"]: r for r in rows}
    groups, ranks, accounts = [], [], {}
    for arm in ARMS:
        bills = [r["executed"] for r in rows if r["variant"] == arm]
        costs = {key: sum(b[key] for b in bills) for key in bills[0] if key not in ("max_replay", "handles")}
        costs["handles"] = np.sum([b["handles"] for b in bills], axis=0).tolist()
        costs["max_replay"] = max(b["max_replay"] for b in bills)
        accounts[arm] = costs

    for cell in SPEC["cells"]:
        subset = [j for j in jobs if j["seed"][1] == cell and j["variant"] == "full"]
        keys = [j["key"].removesuffix("-full") for j in subset]
        if [j["seed"][2:] for j in subset] != [[i, r] for i in range(SIZE) for r in range(REP)]:
            raise ValueError("Teacher order mismatch")
        for arm in ARMS:
            items = [results[k+"-"+arm] for k in keys]
            row = dict(cell=cell, arm=arm, n_param=len(items[0]["labels"]),
                       initial_energy=float(np.mean([r["initial_panels"] for r in items])))
            for stage in ("initial", "final"):
                row[stage] = {}
                for measure in ("mean", "pair"):
                    spectra = [r["diagnostics"][stage][measure] for r in items]
                    row[stage][measure] = dict(
                        full=sum(s["rank"] == row["n_param"] for s in spectra),
                        ranks=[s["rank"] for s in spectra],
                        strong=[s["strong"] for s in spectra],
                        min_ratio=min(s["ratio"] for s in spectra))
            ranks.append(row)

        for limit in CAPS:
            cap = str(limit)
            observations, usage = [], []
            for j, k in zip(subset, keys, strict=True):
                data = previous[k]["scores"][cap]
                score = {label: float(np.mean(v)) for label, v in data.items() if not label.startswith("matched")}
                for label in ("A", "OT", "branchOT"):
                    score[label] = (score[label+"4"]+score[label+"8"])/2
                used = {}
                for arm in ARMS:
                    r = results[k+"-"+arm]
                    points = r["scores"][cap]
                    score[arm] = float(np.mean(points[cap]))
                    score[arm+"_matched"] = float(np.mean([points[str(z)] for z in j["bounds"][cap]]))
                    used[arm] = r["curve"][cap]["paid"]["inverse"]
                    used[arm+"_matched"] = float(np.mean([r["curve"][str(z)]["paid"]["inverse"]
                                                          for z in j["bounds"][cap]]))
                used["A"] = float(np.mean(j["bounds"][cap]))
                observations.append(score)
                usage.append(used)
            blocks = {key: np.array([rec[key] for rec in observations]).reshape(SIZE, REP).mean(axis=1)
                      for key in observations[0]}
            pairs = [("lean", "full"), ("lean_matched", "full_matched")]
            for arm in ARMS:
                pairs.extend((arm, base) for base in ("A", "C", "OT", "branchOT", "A4", "A8"))
                pairs.append((arm+"_matched", "A"))
            diffs = {a+"-"+b: prior.paired(blocks[a]-blocks[b]) for a, b in pairs}
            groups.append(dict(cell=cell, cap=limit, contrasts=diffs,
                               means={k: float(v.mean()) for k,v in blocks.items()},
                               reads={k: float(np.mean([r[k] for r in usage])) for k in usage[0]}))
    choices = {}
    for cell in SPEC["cells"]:
        low, high = [g["contrasts"]["lean-full"] for g in groups if g["cell"] == cell]
        rank = next(r for r in ranks if r["cell"] == cell and r["arm"] == "lean")
        lower, upper = high["ci"]
        verdict = "未决，保留完整"
        if upper < SPEC["margin"] and rank["final"]["mean"]["full"] == SIZE*REP:
            verdict = "优先精简"
        elif lower > SPEC["margin"]:
            verdict = "删参代价明显"
        choices[str(cell)] = dict(verdict=verdict, reversal=low["mean"]*high["mean"] < 0)
    expand = all(g["contrasts"]["full-A"]["mean"] <= SPEC["margin"] for g in groups
                 if g["cap"] == CAPS[-1] and g["cell"] in (4, 5))
    return dict(trajectories=len(rows), bills=accounts, groups=groups, ranks=ranks, choices=choices, expand=expand)


def report(data, sig):
    lines = ["# C2 重复编码线路的删参代价", "",
             "完整版在两个连续任务均达到扩量点估计门槛。" if data["expand"] else
             "完整版未同时满足两项连续任务的扩量门槛，暂缓整体扩量。",
             "", f"NATIVE-016 · 开发初筛 {sig[:16]}。每格 8 位重用的校准教师、每位 2 个训练种子。"
             "归一化能量误差越小越好，A 和分支分别等权平均 K=4、8。"
             "末列为精简减完整，附按教师配对的描述性 95% t 区间，未做多重校正。", "",
             "| 任务 | 总读数上限 | 完整 C2 | 精简 C2 | 原 C | A＋QDM | A＋OT | 分支 OT | 删参差值 [区间] |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for g in data["groups"]:
        diff = g["contrasts"]["lean-full"]
        vals = [g["means"][k] for k in ("full", "lean", "C", "A", "OT", "branchOT")]
        entries = " | ".join(f"**{v:.4f}**" if v==min(vals) else f"{v:.4f}" for v in vals)
        lo, hi = diff["ci"]
        lines.append(f"| {NAMES[g['cell']]} | {g['cap']:,} | {entries} | {diff['mean']:+.4f} [{lo:+.4f}, {hi:+.4f}] |")
    lines += ["", "## 主预算判断", "",
              "相位精简臂利用已知相位族，将 5 参数线路固定三个角后合并为 2 参数单门。"
              "双比特精简臂冻结两个末端偏置为零，仍用相同的 10 个移位位置。"
              "每格删参差区间上限低于 +0.02 且精简版全部末值的平均投影导数满列秩时，才优先精简。"
              "括号内是将两版 C2 截短至各 K 的 A 实际用量后再平均的差值。", "",
              "| 任务 | 完整减 A | 精简减 A | 精简胜完整 | 删参判断 |",
              "|---|---:|---:|---:|---|"]
    for g in data["groups"]:
        if g["cap"] != CAPS[-1]:
            continue
        d, choice = g["contrasts"], data["choices"][str(g["cell"])]
        entries = " | ".join(f"{d[a+'-A']['mean']:+.4f} ({d[a+'_matched-A']['mean']:+.4f})" for a in ARMS)
        flag = "，低档方向反转" if choice["reversal"] else ""
        lines.append(f"| {NAMES[g['cell']]} | {entries} | {d['lean-full']['wins']}/8 | {choice['verdict']}{flag} |")
    lines += ["", "## 参数是否独立", "",
              "分别检查平均归一化 Choi 投影、同模型样本间过程保真度的 Jacobian。"
              "满列秩只支持该点局部独立。样本间保真度会抵消公共旋转，无法单独判定冗余。"
              "相对奇异值门槛为 10⁻⁷，另报 10⁻³ 下的方向数以识别弱方向。范围覆盖全部 16 条轨迹。", "",
              "| 任务 | C2 | 参数 | 初始误差 | 平均投影满秩数 初→末 | 末值投影秩 | 末值内部秩 | 内部较强方向 |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]

    def span(values):
        return str(min(values)) if min(values)==max(values) else f"{min(values)}–{max(values)}"

    for r in data["ranks"]:
        a, b = r["final"]["mean"], r["final"]["pair"]
        label = "完整" if r["arm"]=="full" else "精简"
        lines.append(f"| {NAMES[r['cell']]} | {label} | {r['n_param']} | {r['initial_energy']:.4f} | "
                     f"{r['initial']['mean']['full']}→{a['full']} | {span(a['ranks'])} | {span(b['ranks'])} | {span(b['strong'])} |")
    lines += ["", "## 模拟训练资源", "",
              "| C2 | 教师正向 | 学生正向 | 学生逆 | 教师重放峰值 | 拒绝次数 | 逻辑 CX 合计 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for arm, b in data["bills"].items():
        label = "完整" if arm=="full" else "精简"
        cx = sum(b[k] for k in ("teacher_cx","student_cx","bell_cx"))
        lines.append(f"| {label} | {b['teacher']:,} | {b['student']:,} | {b['inverse']:,} | {b['max_replay']} | {b['rejected']:,} | {cx:,} |")
    lines += ["", "训练按教师加学生源读数计费，包含未完成尾批与重试。梯度按物理门移位，末门同时给偏置和斜率提供梯度。"
              "单次部署双比特用 4 个逻辑 CX，单比特无 CX。评分独立使用精确矩阵和两份 1,024 事件面板。"
              "历史模型没有重训。各 K、实际用量、配对差和每臂资源见[机器汇总](summary.json)。"
              "结果限于本次初筛，未使用独立确认集。", ""]
    return "\n".join(lines)


def checks():
    refspec = importlib.util.spec_from_file_location("original", io.ROOT/SPEC["inputs"][-1])
    ref = importlib.util.module_from_spec(refspec)
    refspec.loader.exec_module(ref)
    ref.check_phase()
    ref.check_zz()
    for n in (1, 2):
        seed = (SPEC["check_seed"], n)
        rng = rng_for(*seed)
        u = rng.uniform(-1, 1, (8, n))
        for arm in ARMS:
            theta = initialize(n, seed, arm, SPEC)
            gen = C2(n, arm, theta, KAPPA)
            if gen.phase:
                baseline = np.array([-np.pi/2, 0., np.pi/2, theta[0], theta[1]-2*KAPPA])
            else:
                params = dict(zip(gen.labels, theta, strict=True))
                baseline = np.array([params.get(k+str(i), 0.) for k in "abcds" for i in range(n)]
                                    + [params[f"g{i}"] for i in range(2*(n-1))])
            enc = gen.encode(u)
            np.testing.assert_allclose(gen.evaluate(enc, theta), [ref.circuit(x, baseline) for x in u],
                                       rtol=0, atol=1e-14)
            sources = gen.draw(rng, len(u))
            grad = np.zeros((len(u), len(theta)))
            for pos in range(len(gen.groups)):
                cols, jac, (high, low) = gen.shifted(enc, pos)
                g = (bell_success(high, sources, False)-bell_success(low, sources, False))/2
                grad[:, cols] = jac*g[:, None]

            def prob(t):
                return bell_success(gen.evaluate(enc,t), sources, False)

            fd = np.stack([(prob(theta+e)-prob(theta-e))/2e-5 for e in np.eye(len(theta))*1e-5], axis=1)
            np.testing.assert_allclose(grad, fd, rtol=0., atol=1e-8)
            s = diagnose(gen, SPEC)
            finer = diagnose(gen, SPEC, order=16)
            np.testing.assert_allclose(s["mean"]["values"], finer["mean"]["values"], atol=1e-8, rtol=0)
            if s["mean"]["rank"] != len(theta):
                raise ValueError("Check point is not locally identifiable")
            print(n, arm, "mean/pair", s["mean"]["rank"], s["pair"]["rank"], flush=True)
    for c in SPEC["cells"]:
        seed = [SPEC["check_seed"], c, 0, 0]
        for arm in ARMS:
            args = (teacher_for(*seed[:3]), seed, arm, SPEC, CONFIG[str(c)])
            full = train(*args, [1,4096,8192])
            short = train(*args, [4096])
            if (full["executed"]["inverse"] != 8192 or full["curve"]["1"]["updates"] != 0
                    or full["curve"]["4096"] != short["curve"]["4096"] or not full["curve"]["8192"]["updates"]):
                raise ValueError("Partial batch or replay failed")
    print("Checks passed: both variants, gate shifts, quadrature, timing cuts and replay.")


def timing(jobs, sig, workers, prep):
    sample = []
    for j in jobs:
        _, c, i, r = j["seed"]
        if i < 2 and r == 0:
            sample.append(dict(j, seed=[SPEC["timing_seed"], c, i, r]))
    with tempfile.TemporaryDirectory(dir=io.ROOT/"runs") as tmp:
        folder = Path(tmp)
        rows, stats, elapsed = collect(sample, folder, sig, workers, "timing")
        recovered, extra, _ = collect(sample, folder, sig, workers, "resume-test")
        if rows != recovered or extra:
            raise ValueError("Resume changed results")
        try:
            read_job(folder, sig+"!", sample[0])
        except ValueError:
            pass
        else:
            raise ValueError("Bad signature accepted")
    durations = [sum(stats[j["key"]][k] for k in ("train", "score", "diagnostics")) for j in sample]

    def makespan(units):
        lanes = [0.] * min(workers, len(sample))
        for d in units:
            lanes[lanes.index(min(lanes))] += d
        return max(lanes)

    overhead = max(0., elapsed-makespan(durations))
    factor = len(jobs)//len(sample)
    measured = dict(signature=sig, workers=workers, timing_seed=SPEC["timing_seed"], samples=stats,
                    sample_seconds=elapsed, input_seconds=prep, checked_resume=True,
                    pilot_trajectories=len(jobs), timing_reads=sum(r["executed"]["inverse"] for r in rows),
                    projected_wall=prep+overhead+makespan(durations*factor),
                    repeated_batches=prep+elapsed*factor,
                    projected_worker_seconds=sum(durations)*factor,
                    projected_receipt_bytes=sum(v["bytes"] for v in stats.values())*factor)
    path = io.ROOT/"research/notes/NATIVE-016-timing.json"
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(io.canonical(measured))
    os.replace(stream.name, path)
    print({k:v for k,v in measured.items() if k != "samples"})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("check", "time", "run", "verify"))
    p.add_argument("--workers", type=int, default=SPEC["workers"])
    args = p.parse_args()
    if args.workers < 1:
        p.error("workers must be positive")
    start = time.monotonic()
    jobs, previous, meta = inputs()
    sig = io.digest(io.canonical(meta))
    prep = time.monotonic()-start
    print(f"Archives verified in {prep:.1f}s. C2 signature {sig[:16]}.", flush=True)
    if args.action == "check":
        return checks()
    if args.action == "time":
        return timing(jobs, sig, args.workers, prep)
    folder = BASE/sig[:16]
    verify = args.action == "verify"

    def publish(name, body):
        if not verify:
            io.publish(folder/name, body)
        if io.read(folder/name) != body:
            raise ValueError(f"Audit failed for {name}")

    if not verify:
        folder.mkdir(parents=True, exist_ok=True)
    publish("manifest.json", meta)
    rows, _, _ = collect(jobs, folder, sig, args.workers, args.action)
    data = dict(signature=sig, split=SPEC["split"], **summary(jobs, previous, rows))
    publish("summary.json", data)
    prior.save_report(folder/"comparison.md", report(data, sig), verify)
    print(f"Complete. Elapsed {time.monotonic()-start:.1f}s. {folder/'comparison.md'}")


if __name__ == "__main__":
    main()
