"""Isolated NATIVE-036 regression tests and local throughput selection."""
from collections import defaultdict
from copy import deepcopy
import os
from pathlib import Path
import platform
import shutil
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import psutil
from ensemble_path import Job, require, train
from ensemble_metrics import aggregate, decision, outcome, score, select
from fair_training import advance
from shared_circuits import circuits, features, rng_for
from shared_scoring import fidelity, off_diagonal, teacher_for


def compare_backend(reference, actual):
    require(len(reference) == len(actual), "Incomplete trials")
    errors = []
    for first, second in zip(reference, actual, strict=True):
        require(first["job"] == second["job"], "Pairing")
        for a, b in zip(first["points"], second["points"], strict=True):
            for k in ("weights", "bill", "paid", "axis", "cap", "updates", "counts", "hit"):
                require(a[k] == b[k], f"Hardware changed {k}")
            for x, y in zip(a["panels"], b["panels"], strict=True):
                require(x["counts"] == y["counts"], "Panel assignment")
                errors.extend(abs(x[k]-y[k]) for k in ("S", "D1_sq", "D2_sq"))
        require(all(first["outcome"][k] == second["outcome"][k] for k in first["outcome"] if k != "S_f"),
                "Hardware changed verdict")
    require(max(errors) <= 1e-10, "Score tolerance exceeded")
    return max(errors)


def mini(cfg):
    cfg = deepcopy(cfg)
    cfg.update(teacher_grid=[0, 1, 319, 320, 321, 640, 12000], teacher_cap=12000,
               total_grid=[319, 320, 321, 640, 8192], total_cap=8192)
    cfg["score"]["student_draws"] = 32
    return cfg


def check_reference(cfg):
    s = mini(cfg)
    for method in s["methods"]:
        j = Job("check", cfg["seeds"]["check"], 0, 0, method, 0)
        points = train(j,s)
        old = SimpleNamespace(base=j.base, cell=1, instance=0, replica=0, k=4,
                              config=(.03, False, 8, 65536, 1.), rule=method)
        for p in points:
            if p["axis"] == "teacher":
                continue
            ref = advance(old, p["cap"])
            np.testing.assert_array_equal(p["weights"], ref["weights"])
            require(p["updates"] == ref["updates"], "Commit mismatch")
            for key in ("teacher", "student", "teacher_cx", "student_cx", "bell_cx", "inverse"):
                require(p["bill"][key] == ref["executed"][key], f"024 billing mismatch {key}")
            opened = ref["executed"]["handles"].copy()
            if method == "dot" and p["cap"] == 320:
                # 024 drew the next 8 zero-use student handles before noticing exhaustion.
                require(opened == [8,8] and ref["executed"]["student"] == 0, "024 zero-use draws")
                opened[1] = 0
            require(p["bill"]["handles"] == opened, "Handle mismatch")
        if method == "ot":
            require([p["updates"] for p in points if p["axis"]=="teacher"] == [0,0,0,1,1,2], "OT boundaries")
        # Independently truncate inside the trajectory. No scoring or later reads can affect it.
        for cap in (319,320,321,640):
            v = dict(s, teacher_cap=cap, teacher_grid=[0,cap], total_grid=[])
            cut = train(j,v)[-1]
            expected = next(p for p in points if p["axis"]=="teacher" and p["cap"]==cap)
            require(cut == expected, "Prefix changed")
        score(j, points, s)
        final = points[-1]
        bank = teacher_for(j.base, 1, 0).bank
        a = fidelity(bank, bank)
        np.fill_diagonal(a, 1.)
        for i, panel in enumerate(final["panels"]):
            inputs = rng_for(s["seeds"]["score"], j.base, 0, 0, 2, 8192, i).random((32,3))
            b = circuits(features(inputs, 4) @ final["weights"], 3)
            c, f = fidelity(bank, b), fidelity(b, b)
            norm = np.sqrt(1-a).mean()
            exact = (2*np.sqrt(1-c).mean()-norm-off_diagonal(np.sqrt(1-f)))/norm
            values = [(a**k).mean()+off_diagonal(f**k)-2*(c**k).mean() for k in (1,2)]
            np.testing.assert_allclose([panel["S"],panel["D1_sq"],panel["D2_sq"]], [exact,*values],
                                       atol=1e-10, rtol=0)
    return dict(methods=4, matched_total_prefixes=20, matched_endpoints=4,
                matched_teacher_prefixes=16, independent_panels=8)


def check_rules(cfg):
    rule = cfg["score"]
    panel = dict(counts=[32]*4, S=.3, D1_sq=0., D2_sq=0.)
    require(aggregate([panel]*2, rule)["hit"], "Inclusive threshold")
    for other in (dict(panel, counts=[31,32,32,32]), dict(panel, S=.30001)):
        require(not aggregate([other]*2, rule)["hit"], "Guard bypass")
    t = [dict(axis="teacher", cap=c, hit=False, S=.31, modes=4, bill={"teacher":c}) for c in cfg["teacher_grid"]]
    t[-1].update(hit=True,S=.3)
    require(outcome(t,cfg)["A"] == 0, "Single crossing")
    t[-2].update(hit=True,S=.3)
    require(outcome(t,cfg)["A"] == 1 and outcome(t,cfg)["L"] == cfg["teacher_cap"], "Final crossing")
    good = dict(L=[-10,-1], A=[0,.1], S_f=[0,.01])
    require(decision(good, cfg["primary"]) == "supported", "Support")
    require(decision(dict(good,L=[0,1]),cfg["primary"]) == "unsupported", "Reject")
    require(decision(dict(good,A=[-.1,.1]),cfg["primary"]) == "inconclusive", "Boundary")


def smoke(run, cfg, directory, bar):
    s = mini(cfg)
    seed = s["seeds"]["check"]
    s.update(tune_teachers=1, eval_teachers=2, eval_starts=1, rate_and_multiplier=[[.03,1],[.03,.25]])
    s["seeds"].update(tune=seed+10, eval=seed+11)
    s["score"].update(max_S=20.,min_mode_mass=0.)
    info = {"backend":"cpu", "smoke":True}
    with run.start_pool(2, 120, bar) as pool:
        # Simulate a stop after one durable receipt.
        subset = run.jobs(s, "tune")[:1]
        run.stage(directory/"tune",run.digest(info),subset,s,pool,False, monitor=bar)
        path = directory/"tune"/(subset[0].key+".json")
        stamp = path.stat().st_mtime_ns
        a = run.study(directory,info,s,pool)
        b = run.study(directory,info,s,verify=True)
        require(a == b and stamp == path.stat().st_mtime_ns and a["ledger"]["paths"] == 16, "Resume")
        rows = [run.read(p)["row"] for p in (directory/"tune").glob("*.json")]
        for row in rows:
            if row["job"]["method"] == "qdm":
                row["outcome"]["A"] = 0
        require(select(rows,s)["zero_hits"] == ["qdm"], "One-arm gate")
        obj = run.read(path)
        obj["row"]["points"][0]["S"] = 0.1
        path.write_bytes(run.encode(obj))
        try:
            run.load_row(path, run.digest(info), subset[0], s)
        except ValueError:
            pass
        else:
            raise ValueError("Tampered receipt accepted")
        stop = directory/"gate"
        stop.mkdir()
        s["score"]["max_S"] = -10.
        r = run.study(stop, info, s, pool)
        require(r["verdict"]=="stopped_at_tuning" and not (stop/"eval").exists(), "Stop failed")
        require(run.study(stop, info, s, verify=True) == r, "Gate verification")
    return dict(resume=True, tamper=True, passed_gate_paths=16, stopped_gate_paths=8)


def memory(stop, data):
    root = psutil.Process()
    while not stop.is_set():
        try:
            data["min_free_gib"] = min(data["min_free_gib"], psutil.virtual_memory().available/2**30)
            rss = sum(p.memory_info().rss for p in [root, *root.children(recursive=True)])
            data["rss_mib"] = max(data["rss_mib"], rss/2**20)
        except psutil.Error:
            pass
        stop.wait(.05)


def host(run):
    gpu = subprocess.check_output(["nvidia-smi","--query-gpu=name,driver_version,memory.free,utilization.gpu",
                                   "--format=csv,noheader"], text=True).strip()
    return dict(cpu=platform.processor(), cores=psutil.cpu_count(False), threads=psutil.cpu_count(),
                gpu=gpu, free_gib=psutil.virtual_memory().available/2**30,
                disk_gib=shutil.disk_usage(run.BASE).free/2**30, cpu_load=psutil.cpu_percent(.5))


def forecast(cfg, trials, cuda_start):
    grouped = defaultdict(list)
    for t in trials:
        grouped[t["workers"],t["backend"]].append(t)
    plans = []
    for (n, backend), sample in grouped.items():
        require(len(sample) == cfg["bench"]["rounds"], "Incomplete timing")
        # Only the training work scales by 8. Score/write volume scales with snapshot count.
        times = []
        for t in sample:
            work = t["wall_s"]-t["io_s"]
            if backend == "cuda":
                # GPU grades on the host while worker processes continue training.
                scaled = max(8*work, 11/3*t["score_s"])
            else:
                share = t["worker_train_s"]/(t["worker_train_s"]+t["score_s"])
                scaled = work*(share*8 + (1-share)*11/3)
            times.append(scaled+11/3*t["io_s"])
        init = median(t["startup_s"] for t in sample) + (cuda_start if backend=="cuda" else 0.)
        times = [init+12*t for t in times]
        plans.append(dict(workers=n,backend=backend, init_s=init, wall_s=median(t["wall_s"] for t in sample),
                          full_s=median(times), tune_s=init+(median(times)-init)/3,
                          range_s=[min(times),max(times)], rss_mib=max(t["rss_mib"] for t in sample),
                          vram_mib=max(t["vram_mib"] for t in sample)))
    best = min(plans, key=lambda t:t["full_s"])
    near = [t for t in plans if t["full_s"] <= (1+cfg["bench"]["tie"])*best["full_s"]
            and t["range_s"][0] <= best["range_s"][1]]
    return plans, min(near, key=lambda t:(t["rss_mib"]+t["vram_mib"], t["full_s"]))


def bench(run, cfg, directory, info, bar):
    machine = host(run)
    require(machine["free_gib"] > 7 and machine["disk_gib"] > 1, "Low resources")
    b = cfg["bench"]
    s = dict(cfg, teacher_grid=[0,16384,b["teacher_cap"]], total_grid=[],
             teacher_cap=b["teacher_cap"], total_cap=b["total_cap"])
    jobs = [Job("timing",cfg["seeds"]["timing"],i,0,m,i) for i in range(4) for m in cfg["methods"]]
    require(len(jobs) == b["paths_per_round"] and not any(
        j.base in (cfg["seeds"]["tune"], cfg["seeds"]["eval"]) for j in jobs), "Timing split")
    trials, reference = [], None
    init = perf_counter()
    import torch
    torch.set_num_threads(1)
    require(torch.cuda.mem_get_info()[0] > 3*2**30, "Low free VRAM")
    from ensemble_metrics import within
    within(np.zeros((2,512,8,8),complex), True)
    cuda_init = perf_counter()-init
    configs = b["processes"]
    for round_id in range(b["rounds"]):
        for idx, n in enumerate(configs[round_id:]+configs[:round_id]):
            tick = perf_counter()
            bar.label = f"Warm {round_id+1}/3 x{n}"
            pool = run.start_pool(n, cfg["timeout_s"], bar)
            startup = perf_counter()-tick
            with pool:
                for cuda in ((False,True) if (round_id+idx)%2==0 else (True,False)):
                    backend = "cuda" if cuda else "cpu"
                    bar.label = f"Bench {round_id+1}/3 x{n} {backend}"
                    data = dict(round=round_id+1,workers=n,backend=backend,startup_s=startup,
                                min_free_gib=100.,rss_mib=0.,vram_mib=0.)
                    torch.cuda.reset_peak_memory_stats()
                    stop = Event()
                    monitor = Thread(target=memory, args=(stop,data),daemon=True)
                    monitor.start()
                    try:
                        with TemporaryDirectory(dir=directory) as tmp:
                            start = perf_counter()
                            rows, part = run.stage(Path(tmp), "timing", jobs, s, pool, cuda, monitor=bar)
                            data.update(part, wall_s=perf_counter()-start,
                                        bytes=sum(p.stat().st_size for p in Path(tmp).glob("*.json")))
                    finally:
                        stop.set()
                        monitor.join()
                    if cuda:
                        data["vram_mib"] = torch.cuda.max_memory_reserved()/2**20
                    if reference is None:
                        reference = rows
                    data.update(score_error=compare_backend(reference,rows),
                                training_hash=run.digest([[p["weights"],p["bill"],p["paid"],p["hit"]]
                                                          for r in rows for p in r["points"]]),
                                reads=sum(r["points"][-1]["bill"]["bell"] for r in rows))
                    require(data["min_free_gib"] > 2, "Memory pressure")
                    trials.append(data)
    plans, choice = forecast(cfg, trials, cuda_init)
    evidence = dict(machine=machine, torch=run.version("torch"), cuda_init_s=cuda_init, trials=trials,
                    plans=plans, choice=choice)
    result = dict(inputs=info, evidence=evidence, sha256=run.digest(evidence))
    run.publish(directory/"selection.json", result)
    bar.label = "Bench"
    return choice


def main(run, cfg, info, action):
    folder = run.ROOT/"timing"/run.digest(info)[:16]
    folder.mkdir(exist_ok=True, parents=True)
    print("Checks and timing", folder, flush=True)
    if action == "check":
        with run.Progress("024 reference", 1) as bar:
            checks = check_reference(cfg)
            check_rules(cfg)
            bar.advance()
        with TemporaryDirectory(dir=folder) as path, run.Progress("Resume seed",1) as bar:
            checks.update(smoke(run,cfg,Path(path),bar))
        print(checks)
        run.publish(folder/"checks.json", dict(inputs=info, checks=checks))
    else:
        require(run.read(folder/"checks.json")["inputs"] == info, "Run check first")
        if (folder/"selection.json").exists():
            print(run.read(folder/"selection.json")["evidence"]["choice"])
            return
        b = cfg["bench"]
        total = 2*b["rounds"]*len(b["processes"])*b["paths_per_round"]
        with run.Progress("CUDA warm",total) as bar:
            choice = bench(run,cfg,folder,info,bar)
        print("Selected", choice)
