"""Isolated self-tests and short CPU trials. Never launch formal training here."""
from contextlib import ExitStack
from itertools import product
import os
from pathlib import Path
import platform
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import psutil
from paired_regions import Progress, io, np, pair, require, stable
import repeat_analysis as analysis


def algebra(cfg):
    # Exact integration over three independent binary starts, each with two binary noises.
    # p=(1,0), q_ir=(.25, .5 + .3 X_i + .4 Z_ir).
    cases = []
    for signs in product((-1, 1), repeat=9):
        x = np.repeat(signs[:3], 2)
        y = .5+.3*x+.4*np.array(signs[3:])
        vectors = np.vstack([[1., 0.], np.column_stack((np.full(6, .25), y))])
        row = analysis.components(vectors @ vectors.T, 3, 2)
        row.update(D=0, R=0, teacher_probe=0, student_probe=0)
        cases.append(analysis.ratios(row, 3, 2))
    bias = .75**2+.5**2
    truth = dict(J=.25, B=bias, I=.09, T=.16, E=bias+.25, orthogonal=.25,
                 nested=bias+.09/3+.16/6, independent6=bias+.25/6)
    err = max(abs(np.mean([c[k] for c in cases])-v) for k, v in truth.items())
    require(err <= 1e-10, "Analytic moments")
    # Perfect recovery and reversal, including the sign and factor of two in the contrast.
    examples = {}
    for label, reverse in [("perfect", False), ("reversed", True)]:
        ids = [0, 1]+([1, 0] if reverse else [0, 1])*6
        z = np.eye(2)[ids]
        raw = analysis.row(cfg, dict(cross=z @ z.T, probe=np.zeros(14)))
        require(raw["N"] == (-2 if reverse else 2) and raw["L"] == raw["H"] == 2,
                "Wrong contrast")
        examples[label] = raw
    rows = {(t, arm): examples["perfect" if arm != "site1" or t % 2 else "reversed"]
            for t, arm in product(range(16), cfg["arms"])}
    test = dict(cfg, teachers=16, bootstrap=100)
    require(analysis.summarize(test, rows)["decision"] == "inconclusive", "Tie")
    for t in range(16):
        rows[t, "local1"] = examples["reversed"]
    require(analysis.summarize(test, rows)["decision"] == "bias", "Bias decision")
    # Add mutually orthogonal unit noise to the six students, leaving p unchanged.
    noisy = np.ones((7, 7))+np.diag([0.]+[1.]*6)
    for t in range(16):
        rows[t, "local1"] = dict(examples["perfect"], **analysis.components(noisy, 3, 2))
    require(analysis.summarize(test, rows)["decision"] == "variance", "Variance decision")
    rows = {k: examples["perfect"] for k in rows}
    require(analysis.summarize(test, rows)["decision"] == "inspect_site", "Negative control")
    rows = {k: dict(v, L=0.) for k, v in rows.items()}
    require(analysis.summarize(test, rows)["decision"] == "insufficient_gap", "Gap guard")
    return float(err)


def validate(app, cfg, sig, folder):
    small = dict(cfg, teachers=1, cap=8192, probe=16, panel=8, bootstrap=100)
    with Progress("Exact moments + 032 replay", 5) as bar:
        err = algebra(small)
        bar.advance()
        app.warm()
        bar.advance()
        seed = (small["seed"], small["n"], 0)
        for arm in small["arms"]:
            for sign in (0, 1):
                key = (small["n"], 0, sign, arm[:-1], int(arm[-1]))
                ref = pair.train(dict(small, total=[small["cap"]]), key)
                got = app.fit(small, pair.teachers(*seed)[sign], seed, seed, sign, arm)
                point = ref["points"]["total"][-1]
                require(got["executed"] == ref["executed"] and all(
                    got[k] == point[k] for k in ("paid", "tail", "updates", "weights")),
                    "032 compatibility")
            bar.advance()
    with TemporaryDirectory(dir=folder) as tmp, app.executor("processes", 2) as pool:
        out = Path(tmp)
        first = app.keys(small)[0]
        app.work(out, sig, small, first)
        todo = app.available(out, sig, small)
        require(len(todo) == 38 and first not in todo, "Could not resume")
        cost = {a: 1 for a in cfg["arms"]}
        app.run(out, sig, small, pool, todo, cost)
        require(not app.available(out, sig, small), "Incomplete receipts")
        result = app.finish(out, sig, small, False)
        require(result == app.finish(out, sig, small, True), "Inconsistent verification")
        with Progress("Replay + tamper check", 40) as bar:
            for k in app.keys(small):
                app.work(out, sig, small, k)
                bar.advance()
            for g in app.groups(small):
                weights = [app.load(out, sig, small, k)["weights"] for k in app.members(small, g)]
                app.work(out, sig, small, g, weights)
                bar.advance()
            bad = app.path(out, first)
            target = io.read(bad)
            target["body"]["state"]["updates"] += 1
            bad.write_bytes(io.canonical(target))
            try:
                app.load(out, sig, small, first)
            except ValueError:
                pass
            else:
                raise RuntimeError("Accepted altered receipt")
            bar.advance()
        # Exercise full-sized held-out arrays without fitting any formal trajectories.
        with Progress("Full panel test", 1) as bar:
            scored = analysis.score(cfg, 0, weights)
            analysis.row(cfg, scored)
            bar.advance()
    return dict(signature=sig, seed=cfg["seed"], trajectories=36, cap=small["cap"],
                groups=3, algebra_cases=512, algebra_max_error=err, matches_032=6,
                resumed=True, replay=True, tamper_rejected=True, decisions=5,
                full_panel=stable(scored), digest=stable(result))


def predict(times, factor, count):
    """Schedule scaled tasks with actual concurrency. Receipt time is per job."""
    free = [0.]*count
    for t in times:
        worker = free.index(min(free))
        free[worker] += t["compute"]*factor+t["receipt"]
    return max(free)


def trial(app, sig, cfg, pool, count, folder, bar, pids):
    spec = cfg["bench"]
    small = dict(cfg, teachers=1, cap=spec["cap"], panel=spec["panel"])
    tasks = {k: None for k in app.keys(small)}
    proc = [psutil.Process(pid) for pid in pids | {os.getpid()}]
    rss = []
    free = []

    def sample():
        rss.append(sum(p.memory_info().rss for p in proc))
        free.append(psutil.virtual_memory().available)

    def measure(config, tasks):
        tic = perf_counter()
        jobs = [pool.submit(app.work, folder, sig, config, k, w) for k, w in tasks.items()]
        todo = set(jobs)
        while todo:
            ready, todo = app.wait(todo, timeout=.12, return_when=app.FIRST_COMPLETED)
            for job in ready:
                job.result()
            bar.advance(len(ready))
            sample()
        return perf_counter()-tic, [job.result() for job in jobs]

    train_wall, fits = measure(small, tasks)
    # Replicate a full scoring queue with fresh timing teachers and panels but reuse
    # the 36 short fits. These are speed probes only and never enter inference.
    tic = perf_counter()
    bank = {a: [app.load(folder, sig, small, k)["weights"] for k in app.members(small, (0, a))]
            for a in cfg["arms"]}
    scores = {g: bank[g[1]] for g in app.groups(cfg)}
    read_wall = perf_counter()-tic
    score_wall, panels = measure(dict(cfg, panel=small["panel"]), scores)
    require(min(free) > 2*2**30, "Insufficient RAM")
    # Correct the last-wave imbalance in a 36-fit trial. Keep mean non-worker overhead.
    many = [entry for j in range(0, len(fits), 3) for _ in range(cfg["teachers"])
            for entry in fits[j:j+3]]
    train_sec = predict(many, cfg["cap"]/small["cap"], count)
    train_sec += cfg["teachers"]*max(0, train_wall-predict(fits, 1, count))
    score_sec = predict(panels, (cfg["panel"]/small["panel"])**2, count)
    score_sec += max(0, score_wall-predict(panels, 1, count))+cfg["teachers"]*read_wall
    return dict(processes=count, wall=train_wall+read_wall+score_wall, train_wall=train_wall,
                score_wall=score_wall, read_wall=read_wall, max_rss=max(rss), min_free=min(free),
                train_estimate=train_sec, score_estimate=score_sec,
                digest=stable([r["digest"] for r in fits+panels]), fits=fits, scores=panels)


def bench(app, cfg, sig, folder):
    options = cfg["bench"]["processes"]
    rounds = cfg["bench"]["rounds"]
    report = dict(signature=sig, seed=cfg["seed"], platform=platform.platform(),
                  cpu=platform.processor(), physical=psutil.cpu_count(False), logical=psutil.cpu_count(),
                  initial_memory=psutil.virtual_memory().available, cpu_load=psutil.cpu_percent(.25),
                  disk_free=psutil.disk_usage(str(folder)).free, startup={}, runs=[])
    require(report["initial_memory"] > 10*2**30 and report["cpu_load"] < 60,
            "Postpone benchmark until the machine is idle")
    pools, ids = {}, {}
    app.warm()
    with ExitStack() as stack, Progress("CPU setup + trials", len(options)*(1+rounds*84)) as bar:
        for n in options:
            require(psutil.virtual_memory().available > 5*2**30, "Memory headroom")
            before = {p.pid for p in psutil.Process().children()}
            tic = perf_counter()
            pool = pools[n] = stack.enter_context(app.executor("processes", n))
            jobs = [pool.submit(app.warm) for _ in range(n)]
            for job in jobs:
                job.result()
            report["startup"][str(n)] = perf_counter()-tic
            ids[n] = {p.pid for p in psutil.Process().children()}-before
            require(len(ids[n]) >= n, "Could not identify worker processes")
            bar.advance()
        for i in range(rounds):
            for n in options[i:]+options[:i]:
                with TemporaryDirectory(dir=folder) as tmp:
                    r = trial(app, sig, cfg, pools[n], n, Path(tmp), bar, ids[n])
                r.update(round=i+1, estimate=report["startup"][str(n)]+r["train_estimate"]+r["score_estimate"])
                report["runs"].append(r)
                require(r["digest"] == report["runs"][0]["digest"], "Different numerical results or bills")
    return report


def choose(cfg, sig, report, checks):
    groups = {n: [r for r in report["runs"] if r["processes"] == n] for n in cfg["bench"]["processes"]}
    times = {n: [r["estimate"] for r in group] for n, group in groups.items()}
    best = min(times, key=lambda n: median(times[n]))
    a = times[best]
    pick = min(n for n, v in times.items()
               if median(v) <= (1+cfg["bench"]["tie"])*median(a)
               and min(v) <= max(a) and max(v) >= min(a))
    weights = {arm: median(x["compute"] for r in groups[pick] for x in r["fits"] if x["key"][1] == arm)
               for arm in cfg["arms"]}
    return dict(signature=sig, processes=pick, estimates=times[pick], median=median(times[pick]),
                weights=weights, checks=stable(checks), timing=stable(report))


def prepare(app, action, sig, folder):
    spec = app.SPEC
    root = spec["check_seed" if action == "check" else "timing_seed"]
    cfg = dict(spec, teacher_seed=root, seed=root)
    if action == "check":
        result = validate(app, cfg, sig, folder)
        io.publish(folder/"checks.json", result)
        io.publish(folder/"bounds032.json", analysis.old_bounds(cfg))
        print(result, flush=True)
        return
    checks = io.read(folder/"checks.json")
    require(checks["signature"] == sig, "Run check before bench")
    path = folder/"timing.json"
    if not path.exists():
        io.publish(path, bench(app, cfg, sig, folder))
    report = io.read(path)
    require(report["signature"] == sig, "Wrong timing signature")
    choice = choose(cfg, sig, report, checks)
    io.publish(folder/"selection.json", choice)
    print(choice, flush=True)
