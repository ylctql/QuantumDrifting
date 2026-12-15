"""Static A4 reachability diagnostic. Simulator truth is confined to this program."""
import os
import sys
import json
import itertools
import platform
import shutil
import subprocess
import statistics
import time
import tempfile
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version

for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = os.environ.get("A4_BLAS", "1")

import numpy as np
import psutil
from curve_progress import Progress
from run import ROOT, digest, canonical, publish, read

sys.path.insert(0, str(ROOT / "experiments"))
from shared_circuits import rng_for, features, grid, spins, layer, circuits
from shared_scoring import teacher_for, fidelity

CARD = "NATIVE-071"
OUT = ROOT / "runs" / CARD
PLAN = read(ROOT / "research/notes/a4_reachability_design.json")
CFG = PLAN["fit"]
RULE = PLAN["score"]
ARMS = PLAN["arms"]
H = grid(4)
B = H * np.array([1., -1., -1., -1.])
GRIDS = dict(grid4=H, opposite4=B, cube8=np.vstack([H, B]))
Z = spins(3)
PHASE = np.hstack((Z, Z[:, :-1]*Z[:, 1:]))
MASKS = [np.arange(8) ^ k for k in (4, 2, 1)]
SEEDS = PLAN["root_seeds"]
PROBE = SEEDS["timing"]
NOW = time.perf_counter


def require(ok, message):
    if not ok:
        raise ValueError(message)


def bank(i, timing):
    require(i in range(4) and PLAN["teacher_access"]["tune_seed"] == 360214, "teacher split")
    return teacher_for(PROBE if timing else 360214, 1, i).bank


def plan_matrix(cost):
    # With C in [0,1], exp(-C/0.02) has no underflow. Center log-potentials
    # before exponentiation, factor the reductions through the fixed kernel.
    m, n = cost.shape
    kernel = np.exp(-cost / CFG["sinkhorn_epsilon"])
    v = np.zeros(n)
    for _ in range(CFG["iterations"]):
        v -= v.max()
        u = -np.log(m*(kernel @ np.exp(v)))
        u -= u.max()
        v = -np.log(n*(kernel.T @ np.exp(u)))
    coupling = np.exp(u[:, None]+v)*kernel
    residual = max(abs(coupling.sum(0)-1/n).max(), abs(coupling.sum(1)-1/m).max())
    return coupling, float(residual)


def layer_pullback(a, adj):
    # RX commutes with X on the input index. The remaining gates are diagonal.
    rx = np.stack([(adj.conj()*a[:, :, mask]).sum((1, 2)).imag for mask in MASKS], axis=1)
    phase = (adj.conj()*a).sum(axis=2).imag @ PHASE
    return .5*np.hstack((rx, phase))


def objective(w, design, teacher, energy, frozen=None):
    n = len(design)
    a, b = np.split(design @ w, 2, axis=1)
    l, r = layer(a, 3), layer(b, 3)
    s = (r @ l).reshape(n, 64)
    t = teacher.reshape(4, 64)
    overlap = s @ t.conj().T / 8
    cost = (1-abs(overlap)**2).clip(0, 1)
    coupling, err = plan_matrix(cost.T) if frozen is None else (frozen, 0.)
    loss = np.sum(cost*coupling.T)
    dc = coupling.T.copy()
    adj = np.zeros_like(s)
    if energy:
        eps = CFG["distance_smoothing"]
        xy = np.sqrt(cost+eps)
        xx = s @ s.conj().T / 8
        ss = np.sqrt((1-abs(xx)**2).clip(0, 1)+eps)
        tt = np.sqrt((1-abs(t @ t.conj().T/8)**2).clip(0, 1)+eps)
        denom = tt.mean()-np.sqrt(eps)
        factor = CFG["energy_weight_after_200"]/denom
        loss += factor*(2*xy.mean()-tt.mean()-ss.mean())
        dc += factor/(4*n*xy)
        adj += (factor/(n*n*ss)*xx) @ s / 4
    adj -= (dc*overlap) @ t / 4
    adj = adj.reshape(n, 8, 8)
    gl = layer_pullback(l, r.conj().transpose(0, 2, 1) @ adj)
    gr = layer_pullback(r, adj @ l.conj().transpose(0, 2, 1))
    return float(loss), design.T @ np.hstack((gl, gr)), coupling, err


def fit(job):
    i, arm, j, timing, steps = job
    target = bank(i, timing)
    init = (PROBE, 2) if timing else (SEEDS["init"],)
    draws = (PROBE, 3) if timing else (SEEDS["fit"],)
    w = H.T @ rng_for(*init, i, j).normal(0, CFG["start_std"], (4, 16))
    lr, b1, b2, eps = CFG["adam"]
    m, v = np.zeros_like(w), np.zeros_like(w)
    errors = []
    for k in range(1, steps+1):
        # Identical columns in a balanced discrete batch have identical dual
        # variables. Collapse their multiplicities exactly (tested in selfcheck).
        if arm == "continuous":
            x = features(rng_for(*draws, i, j, k).random((CFG["batch_size"], 3)), 4)
        else:
            x = GRIDS[arm]
        loss, g, _, error = objective(w, x, target, k > steps//2)
        errors.append(error)
        m = b1*m+(1-b1)*g
        v = b2*v+(1-b2)*g*g
        rate = lr if k <= steps*3//4 else CFG["rate_after_300"]
        w -= rate*(m/(1-b1**k))/(np.sqrt(v/(1-b2**k))+eps)
        require(np.isfinite(w).all() and np.isfinite(loss), "non-finite fit")
    return dict(instance=i, arm=arm, replica=j, steps=steps, weights=w.tolist(),
                residual_max=max(errors), residual_last=errors[-1],
                residual_over_1e3=sum(e > .001 for e in errors),
                worker_peak=psutil.Process().memory_info().rss)


def gram(units, gpu):
    flat = units.reshape(len(units), -1)
    if gpu:
        import torch
        x = torch.as_tensor(flat, device="cuda")
        return ((x.conj() @ x.T / 8).abs().square().clamp(0., 1.)).cpu().numpy()
    return np.clip(abs(flat.conj() @ flat.T / 8)**2, 0., 1.)


def score(w, arm, i, phase, timing=False, gpu=False):
    target = bank(i, timing)
    t = fidelity(target, target)
    np.fill_diagonal(t, 1.)
    norm = np.sqrt(1-t).mean()
    require(norm > 1e-12, "degenerate teacher")
    n = RULE["student_draws"]
    metrics, counts = [], []
    population = None
    if arm in GRIDS:
        units = circuits(GRIDS[arm] @ w, 3)
        f = fidelity(target, units)
        self_f = fidelity(units, units)
        np.fill_diagonal(self_f, 1.)
        mass = hits(f)/len(units)
        s = (2*np.sqrt(1-f).mean()-norm-np.sqrt(1-self_f).mean())/norm
        population = dict(S=float(s), mass=mass.tolist(), fidelity=f.tolist(),
                          hit=bool(s <= RULE["max_S"] and min(mass) >= RULE["min_mode_mass"]))
    for k in range(RULE["panels"]):
        seed = (PROBE, 4, SEEDS[phase]) if timing else (SEEDS[phase],)
        rng = rng_for(*seed, i, k)
        if arm in GRIDS:
            ids = rng.integers(len(units), size=n)
            cross, within = f[:, ids], self_f[np.ix_(ids, ids)]
        else:
            sample = circuits(features(rng.random((n, 3)), 4) @ w, 3)
            cross, within = fidelity(target, sample), gram(sample, gpu)
        np.fill_diagonal(within, 1.)
        dist = np.sqrt(1-within).sum()/(n*(n-1))
        s = (2*np.sqrt(1-cross).mean()-norm-dist)/norm
        d = [np.mean(t**p)+(np.sum(within**p)-n)/(n*(n-1))-2*np.mean(cross**p)
             for p in (1, 2)]
        metrics.append([float(s), *map(float, d)])
        counts.append(hits(cross).tolist())
    total = np.sum(counts, axis=0)
    s, d1, d2 = np.mean(metrics, axis=0)
    threshold = n*RULE["panels"]*RULE["min_mode_mass"]
    covered = int(np.sum(total >= threshold))
    return dict(S=float(s), D1_sq=float(d1), D2_sq=float(d2), counts=total.tolist(),
                uncovered=int(n*RULE["panels"]-total.sum()), modes=covered,
                margin=int(total.min()-threshold), hit=bool(covered == 4 and s <= RULE["max_S"]),
                panel_metrics=metrics, panel_counts=counts, population=population)


def hits(f):
    return np.bincount(f.argmax(0)[f.max(0) >= RULE["min_fidelity"]], minlength=4)


def selfcheck():
    from scipy.special import logsumexp
    target = bank(0, True)
    rng = rng_for(PROBE, 5)
    w = rng.normal(size=(4, 16))*.2
    x = features(rng.random((64, 3)), 4)
    checks = {}
    for energy in (False, True):
        _, grad, plan, residual = objective(w, x, target, energy)
        approx = np.empty_like(grad)
        for index in np.ndindex(w.shape):
            delta = np.zeros_like(w)
            delta[index] = 1e-6
            approx[index] = (objective(w+delta, x, target, energy, plan)[0] -
                             objective(w-delta, x, target, energy, plan)[0])/2e-6
        checks["gradient_"+str(energy)] = float(np.max(abs(grad-approx)))
    logk = (fidelity(target, circuits(x @ w, 3))-1)/CFG["sinkhorn_epsilon"]
    v = np.zeros(64)
    for _ in range(80):
        u = -np.log(4)-logsumexp(logk+v, axis=1)
        v = -np.log(64)-logsumexp(logk+u[:, None], axis=0)
    checks["log_domain"] = float(abs(plan-np.exp(logk+u[:, None]+v)).max())
    checks["initial_marginal"] = residual
    for arm in ("grid4", "cube8"):
        a = GRIDS[arm]
        g = objective(w, a, target, True)[1]
        large = objective(w, np.tile(a, (64//len(a), 1)), target, True)[1]
        checks[arm+"_batch"] = float(abs(g-large).max())
    # Independent 036 scorer with an isolated mock job, never a formal split.
    import ensemble_metrics
    for arm in ARMS:
        test = score(w, arm, 0, "test", True)
        panels = []
        for k in range(2):
            rnd = rng_for(PROBE, 4, SEEDS["test"], 0, k)
            mat = features(rnd.random((512, 3)), 4) if arm == "continuous" else (
                GRIDS[arm][rnd.integers(len(GRIDS[arm]), size=512)])
            panels.append(circuits(mat @ w, 3))
        d = ensemble_metrics.within(np.array(panels), False)
        tt = fidelity(target, target)
        np.fill_diagonal(tt, 1.)
        norm = np.sqrt(1-tt).mean()
        ref = []
        for b, (dist, f, f2) in zip(panels, d):
            cross = fidelity(target, b)
            ref.append(dict(counts=hits(cross).tolist(), S=(2*np.sqrt(1-cross).mean()-norm-dist)/norm,
                            D1_sq=tt.mean()+f-2*cross.mean(), D2_sq=(tt**2).mean()+f2-2*(cross**2).mean()))
        val = ensemble_metrics.aggregate(ref, RULE)
        require(test["counts"] == val["counts"] and test["hit"] == val["hit"], "036 counts")
        checks[arm+"_score"] = float(max(abs(test[k]-val[k]) for k in ("S", "D1_sq", "D2_sq")))
    require(max(checks.values()) < 1e-7, str(checks))
    return checks


PROTO = read(ROOT / "research/protocols" / (CARD+".json"))
BENCH = PROTO["benchmark"]


def manifest():
    paths = [PROTO["entry"], f"research/cards/{CARD}.md", f"research/protocols/{CARD}.json",
             *PROTO["inputs"]]
    return dict(python=platform.python_version(), versions={n: version(n) for n in PROTO["packages"]},
                inputs={p: digest((ROOT / p).read_bytes()) for p in paths})


def inventory():
    import winreg
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as reg:
        cpu = winreg.QueryValueEx(reg, "ProcessorNameString")[0]
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.free,memory.total,utilization.gpu",
                                   "--format=csv,noheader"], text=True).strip()
    return dict(cpu=cpu.strip(), cores=psutil.cpu_count(False), threads=os.cpu_count(),
                cpu_pct=psutil.cpu_percent(.3), ram=psutil.virtual_memory().available,
                disk=shutil.disk_usage(ROOT).free, gpu=gpu)


def pool_for(config):
    os.environ["A4_BLAS"] = str(config[1])
    return ProcessPoolExecutor(max_workers=config[0])


def warm(n):
    time.sleep(.08)
    return os.getpid()


def key(job):
    i, arm, j = job[:3]
    return f"{i}-{arm}-{j}"


def signed(folder, name, sig, data=None):
    path = folder/(name+".json")
    if data is not None:
        body = dict(signature=sig, name=name, data=data)
        publish(path, dict(body=body, sha256=digest(canonical(body))))
    receipt = read(path)
    body = receipt["body"]
    require(body["name"] == name and body["signature"] == sig
            and receipt["sha256"] == digest(canonical(body)), "invalid receipt "+name)
    return body["data"]


def execute(pool, jobs, folder, sig, gpu, progress=None):
    started = NOW()
    tasks = {pool.submit(fit, job): job for job in jobs}
    results = {}
    peaks = []
    score_s = write_s = 0.
    for future in as_completed(tasks, timeout=PROTO["timeout_seconds"]):
        job = tasks[future]
        i, arm, j, timing, steps = job
        row = future.result()
        require([row[k] for k in ("instance", "arm", "replica", "steps")] == [i, arm, j, steps],
                "fit job mismatch")
        peaks.append(row.pop("worker_peak"))
        start = NOW()
        row["selection"] = score(np.array(row["weights"]), arm, i, "select", timing, gpu)
        score_s += NOW()-start
        start = NOW()
        results[key(job)] = signed(folder, key(job), sig, row)
        write_s += NOW()-start
        if progress:
            progress.advance()
    return results, dict(wall=NOW()-started, score_s=score_s, write_s=write_s,
                         worker_rss=max(peaks, default=0))


def assert_same(a, b, tol=1e-7):
    if isinstance(a, dict):
        require(a.keys() == b.keys(), "inconsistent keys")
        return max((assert_same(a[k], b[k], tol) for k in a), default=0.)
    if isinstance(a, list):
        require(len(a) == len(b), "length mismatch")
        return max((assert_same(x, y, tol) for x, y in zip(a, b)), default=0.)
    if isinstance(a, float):
        diff = abs(a-b)
        require(diff < tol, f"numerical mismatch {a} vs {b}")
        return diff
    require(a == b, f"discrete mismatch {a} vs {b}")
    return 0.


def bench():
    started = NOW()
    info = inventory()
    manifest_data = manifest()
    sig = digest(canonical(manifest_data))
    out = OUT/"timing"/sig[:16]
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(i, arm, 0, True, BENCH["steps"]) for i in range(4) for arm in ARMS]
    configs = BENCH["configurations"]
    require(len(jobs) == BENCH["jobs"], "bench workload")
    reference = None
    trials = [[] for _ in configs]
    gpu_setup, gpu_peak = 0., 0
    # Only one process pool lives at a time. Alternate order between rounds.
    with Progress("071 benchmark", len(configs)*BENCH["repetitions"]+1) as progress:
        checks = selfcheck()
        progress.advance()
        for rep in range(BENCH["repetitions"]):
            order = list(range(len(configs)))
            if rep == 1:
                order.reverse()
            if rep == 2:
                order = order[2:]+order[:2]
            for ci in order:
                config = configs[ci]
                num, _, gpu = config
                if gpu and not gpu_setup:
                    t0 = NOW()
                    import torch
                    gram(np.eye(8, dtype=complex), True)
                    torch.cuda.synchronize()
                    gpu_setup = NOW()-t0
                t0 = NOW()
                with pool_for(config) as pool:
                    list(pool.map(warm, range(num)))
                    startup = NOW()-t0
                    with tempfile.TemporaryDirectory(dir=out) as tmp:
                        result, stats = execute(pool, jobs, Path(tmp), sig, gpu)
                        if reference is None:
                            reference = result
                        diff = assert_same(reference, result, BENCH["equal_tol"])
                        stats["max_error"] = diff
                        stats["rss"] = psutil.Process().memory_info().rss+num*stats["worker_rss"]
                        stats["available"] = psutil.virtual_memory().available
                        if gpu:
                            gpu_peak = torch.cuda.max_memory_reserved()
                stats["startup"] = startup
                stats["overhead"] = NOW()-t0-stats["wall"]
                stats["est"] = (stats["overhead"]+(gpu_setup if gpu else 0)
                                + stats["wall"]*(PLAN["audit_totals"]["steps"]/(len(jobs)*BENCH["steps"]))
                                + stats["score_s"]*20/len(jobs))
                trials[ci].append(stats)
                progress.advance()
                require(NOW()-started < 180, "timing budget")
    med = [statistics.median(t["est"] for t in group) for group in trials]
    eligible = [k for k in range(len(med)) if med[k] <= min(med)*(1+BENCH["tie"])]
    win = min(eligible, key=lambda k: (max(t["rss"] for t in trials[k]), med[k]))
    data = dict(manifest=manifest_data, hardware=info, checks=checks, trials=trials,
                configs=configs, estimated=med, selected=configs[win], cuda_setup=gpu_setup,
                gpu_peak=gpu_peak, duration=NOW()-started)
    # Do not replace a previously chosen profile on a benchmark repeat.
    report = out/"benchmark.json"
    if report.exists():
        report = out/("repeat-"+digest(canonical(data))[:12]+".json")
    publish(report, data)
    print(report.relative_to(ROOT), "seconds", med, "selected", configs[win], flush=True)


def choose(rows):
    result = {}
    for i, arm in itertools.product(range(4), ARMS):
        def rank(j):
            val = rows[key((i, arm, j))]["selection"]
            return (-int(val["hit"]), -val["modes"], val["S"], j)
        result[f"{i}-{arm}"] = min(PLAN["replicas"], key=rank)
    return result


def test(rows, picks, gpu=False):
    result = {}
    for i in range(4):
        for phase, arms in [("test", ARMS), ("transfer", PLAN["transfer_from_selected_grid4"])]:
            for dest in arms:
                src = dest if phase == "test" else "grid4"
                j = picks[f"{i}-{src}"]
                w = np.array(rows[key((i, src, j))]["weights"])
                result[f"{i}-{phase}-{dest}"] = score(w, dest, i, phase, False, gpu)
    return result


def run(mode):
    require(os.environ.get("A4_BLAS", "1") == "1", "use default parent thread setup")
    inputs = manifest()
    folder = OUT/"timing"/digest(canonical(inputs))[:16]
    timing = read(folder/"benchmark.json")
    require(timing["manifest"] == inputs, "invalid benchmark")
    cfg = timing["selected"]
    signature = dict(inputs=inputs, config=cfg, profile=digest(canonical(timing)))
    sig = digest(canonical(signature))
    dest = OUT/sig[:16]
    perform = mode == "run"
    if perform:
        dest.mkdir(parents=True, exist_ok=True)
        publish(dest/"manifest.json", signature)
    require(read(dest/"manifest.json") == signature, "signature mismatch")
    jobs = [(i, arm, j, False, CFG["steps"]) for j in PLAN["replicas"]
            for i in range(4) for arm in ARMS]
    rows = {}
    for job in jobs:
        k = key(job)
        if (dest/(k+".json")).exists():
            row = signed(dest, k, sig)
            require([row[t] for t in ("instance", "arm", "replica")] == list(job[:3])
                    and row["steps"] == job[-1], "cached key")
            rows[k] = row
    require(perform or len(rows) == len(jobs), "incomplete run")
    missing = [job for job in jobs if key(job) not in rows]
    if mode == "replay":
        with tempfile.TemporaryDirectory(dir=OUT) as tmp, Progress("071 replay", len(jobs)) as pg:
            with pool_for(cfg) as pool:
                rerun, _ = execute(pool, jobs, Path(tmp), sig, cfg[2], pg)
                assert_same(rows, rerun)
    elif perform:
        with Progress("071 fit", len(jobs), len(rows)) as pg:
            if missing:
                with pool_for(cfg) as pool:
                    fresh, _ = execute(pool, missing, dest, sig, cfg[2], pg)
                    rows.update(fresh)
    require(len(rows) == PROTO["units"], "fit count")
    if not perform:
        with Progress("071 scores", len(rows)) as pg:
            for row in rows.values():
                val = score(np.array(row["weights"]), row["arm"], row["instance"], "select")
                assert_same(row["selection"], val)
                pg.advance()
    picks = choose(rows)
    require(len(picks) == PROTO["selected"], "choice count")
    locked = signed(dest, "lock", sig, picks if perform else None)
    require(locked == picks, "selection drift")
    with Progress("071 heldout", 1) as pg:
        evaluation = test(rows, locked, perform and cfg[2])
        require(len(evaluation) == PROTO["selected"]+PROTO["transfer"], "test count")
        summary = dict(scores=evaluation, passes={
            arm: sum(evaluation[f"{i}-test-{arm}"]["hit"] for i in range(4))
            for arm in ARMS}, budget=PLAN["audit_totals"],
            max_residual=max(row["residual_max"] for row in rows.values()),
            flagged_steps=sum(row["residual_over_1e3"] for row in rows.values()))
        stored = signed(dest, "summary", sig, summary if perform else None)
        assert_same(stored, summary)
        pg.advance()
    print(dest.relative_to(ROOT), mode, summary["passes"], "flagged", summary["flagged_steps"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["bench", "run", "verify", "replay"])
    mode = parser.parse_args().mode
    if mode == "bench":
        bench()
    else:
        run(mode)
