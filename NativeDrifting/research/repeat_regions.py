"""NATIVE-033: nested A4 retraining, signed receipts, independent scoring and audit."""
import argparse
from concurrent.futures import FIRST_COMPLETED, wait
from itertools import product
import sys
from time import perf_counter

# Load the signed 032 backend first. It pins numerical libraries to one thread.
import paired_regions as parent
from paired_regions import (Progress, d, exclusive, executor, host, io, np, pair,
                            require, rng_for, stable)
import repeat_analysis as analysis

SPEC = io.read(io.ROOT/"research/protocols/NATIVE-033.json")
ROOT = io.ROOT/"runs"/SPEC["card"]


def manifest():
    base = parent.manifest()
    require(stable(base) == SPEC["parent_sha256"] and parent.SPEC["seed"] == SPEC["teacher_seed"],
            "Expected the signed 032 backend, environment and teacher seed")
    return dict(card=SPEC["card"], split=SPEC["split"], parent=base,
                files={k: io.digest(io.project_file(k).read_bytes()) for k in SPEC["files"]})


def groups(cfg):
    return list(product(range(cfg["teachers"]), cfg["arms"]))


def members(cfg, group):
    return [(*group, i, r, s) for i, r, s in
            product(range(cfg["starts"]), range(cfg["repeats"]), (0, 1))]


def keys(cfg):
    # Interleave arms and teacher pairs to spread the expensive updates across the pool.
    return [key for batch in zip(*(members(cfg, g) for g in groups(cfg))) for key in batch]


def fit(cfg, teacher, init_seed, stream_seed, sign, arm):
    """Same position-wise Adam and last complete update as 032, separate RNG roots."""
    n, alpha = cfg["n"], float(arm[-1])
    w = d.models((*init_seed, 91), n)[1].weights
    order_rng = rng_for(*stream_seed, 93)
    streams = [rng_for(*stream_seed, 94)]+[rng_for(*stream_seed, 95, sign, j) for j in range(5)]
    first, second = np.zeros_like(w), np.zeros_like(w)
    counts = np.zeros((2, len(d.FIELDS)), np.int64)
    left, width, t = cfg["cap"], w.shape[1], 0
    while left:
        if t % width == 0:
            order = order_rng.permutation(width)
        j = int(order[t % width])
        before = counts.copy()
        args = (alpha, *streams, left, counts)
        if arm == "site1":
            rem, g = pair.site_step(teacher, w, n, j, *args)
        else:
            rem, g = d.step(teacher, w, n, j, True, *args)
        if rem < 0:
            break
        first[:, j] = .9*first[:, j]+.1*g
        second[:, j] = .999*second[:, j]+.001*g*g
        age = t//width+1
        w[:, j] += cfg["rate"]*(first[:, j]/(1-.9**age))/(np.sqrt(second[:, j]/(1-.999**age))+1e-8)
        left, t = rem, t+1
    paid = d.charge(before if left else counts, n)
    return dict(weights=w.tolist(), updates=t, paid=paid, tail=cfg["cap"]-paid["inverse"],
                executed=d.charge(counts, n))


def train(cfg, key):
    tid, arm, i, r, s = key
    teacher = pair.teachers(cfg["teacher_seed"], cfg["n"], tid)[s]
    base = (cfg["seed"], cfg["n"], tid, i)
    return fit(cfg, teacher, base, (*base, r), s, arm)


def audit_fit(cfg, key, state):
    n, a = cfg["n"], int(key[1][-1])
    b, e = state["paid"], state["executed"]
    host.check_bill(n, b, a, state["updates"])
    host.check_bill(n, e, a)
    require(e["inverse"] == cfg["cap"] and e["inverse"]-b["inverse"] == state["tail"] >= 0
            and all(e[s][k] >= b[s][k] for k in d.FIELDS for s in ("P", "Q")),
            "Invalid budget or tail")
    require(np.shape(state["weights"]) == (4, 6*n-2) and np.isfinite(state["weights"]).all(),
            "Invalid endpoint")


def path(folder, key):
    return folder/("-".join(map(str, key))+".json")


def load(folder, sig, cfg, key):
    receipt = io.read(path(folder, key))
    body = receipt["body"]
    require(receipt["sha256"] == stable(body) and body["signature"] == sig
            and body["key"] == list(key), f"Damaged or foreign receipt {key}")
    state = body["state"]
    if len(key) == 5:
        audit_fit(cfg, key, state)
    else:
        analysis.row(cfg, state)
    return state


def work(folder, sig, cfg, key, weights=None):
    start = perf_counter()
    if weights is None:
        state = train(cfg, key)
        audit_fit(cfg, key, state)
    else:
        state = analysis.score(cfg, key[0], weights)
        state["inputs"] = stable(weights)
        analysis.row(cfg, state)
    mid = perf_counter()
    body = dict(key=list(key), signature=sig, state=state)
    io.publish(path(folder, key), dict(sha256=stable(body), body=body))
    require(load(folder, sig, cfg, key) == state, "Write/read mismatch")
    return dict(key=key, digest=stable(state), compute=mid-start, receipt=perf_counter()-mid)


def available(folder, sig, cfg):
    pending, states = {}, {}
    for key in keys(cfg)+groups(cfg):
        if not path(folder, key).is_file():
            pending[key] = None
            continue
        state = load(folder, sig, cfg, key)
        if len(key) == 5:
            states[key] = state
        else:
            # A missing training receipt may be regenerated. Verify all bindings at finish.
            sub = members(cfg, key)
            if all(k in states for k in sub):
                require(state["inputs"] == stable([states[k]["weights"] for k in sub]),
                        "Stale score for "+str(key))
    return pending


def batch(pool, folder, sig, cfg, tasks, bar, cost=None):
    jobs, done = {}, []
    try:
        for key, weights in tasks.items():
            jobs[pool.submit(work, folder, sig, cfg, key, weights)] = key
        while jobs:
            ready, _ = wait(jobs, timeout=.4, return_when=FIRST_COMPLETED)
            for future in ready:
                done.append(future.result())
                key = jobs.pop(future)
                bar.advance(weight=cost[key[1]] if cost else 1)
            bar.show()
    finally:
        for future in jobs:
            future.cancel()
    return done


def resource(key, state):
    t, arm, i, r, s = key
    out = dict(teacher_id=t, arm=arm, start=i, repeat=r, sign=s,
               updates=state["updates"], tail=state["tail"])
    for name, value in state["executed"].items():
        if isinstance(value, dict):
            out.update({name+"_"+k: v for k, v in value.items()})
        else:
            out[name] = value
    return out


def finish(folder, sig, cfg, verify):
    fits, bills, rows = {}, [], {}
    with Progress("Audit + inference", len(keys(cfg))+len(groups(cfg))+1) as bar:
        for k in keys(cfg):
            state = load(folder, sig, cfg, k)
            fits[k] = state["weights"]
            bills.append(resource(k, state))
            bar.advance()
        for g in groups(cfg):
            state = load(folder, sig, cfg, g)
            require(stable([fits[k] for k in members(cfg, g)]) == state["inputs"], "Panel fit mismatch")
            rows[g] = analysis.row(cfg, state)
            require(rows[g]["L"] == rows[g[0], cfg["arms"][0]]["L"], "Teacher panels differ")
            bar.advance()
        totals = dict(trajectories=len(bills))
        for field in list(bills[0])[5:]:
            agg = max if field.endswith("_peak") else sum
            totals[field] = agg(b[field] for b in bills)
        require(totals["inverse"] == len(bills)*cfg["cap"], "Incorrect total reads")
        report = analysis.summarize(cfg, rows)
        report.update(signature=sig, split=cfg["split"], resources=totals,
                      kernel_evaluations=len(rows)*(2+2*cfg["starts"]*cfg["repeats"])**2*cfg["panel"]**2)
        per_pair = [dict(teacher_id=t, arm=a, **row) for (t, a), row in rows.items()]
        for name, content in [("pairs.csv", host.analysis.csv_bytes(per_pair)),
                              ("resources.csv", host.analysis.csv_bytes(bills)),
                              ("report.md", analysis.report_text(report))]:
            target = folder/name
            if not verify and not target.exists():
                host.analysis.write_file(target, content)
            require(target.read_bytes() == content, "Audit mismatch "+name)
        if not verify:
            io.publish(folder/"summary.json", report)
        require(io.read(folder/"summary.json") == report, "Summary mismatch")
        bar.advance()
    return report


def run(folder, sig, cfg, pool, todo, cost):
    tasks = {k: None for k in keys(cfg) if k in todo}
    if tasks:
        total = len(keys(cfg))
        with Progress("Fit", total, total-len(tasks), sum(cost[k[1]] for k in tasks)) as bar:
            batch(pool, folder, sig, cfg, tasks, bar, cost)
    need = [g for g in groups(cfg) if g in todo]
    if need:
        total = len(groups(cfg))
        with Progress("Score", total, total-len(need)) as bar:
            tasks = {g: [load(folder, sig, cfg, key)["weights"] for key in members(cfg, g)]
                     for g in need}
            batch(pool, folder, sig, cfg, tasks, bar)


def warm():
    cfg = dict(SPEC, seed=SPEC["check_seed"], teacher_seed=SPEC["check_seed"],
               cap=2048, panel=3, probe=3)
    w = [train(cfg, (0, arm, 0, 0, 0))["weights"] for arm in ("local1", "site1")]
    analysis.score(cfg, 0, w)
    return host.os.getpid()


def execute(action):
    man = manifest()
    sig = stable(man)
    folder, timing = ROOT/sig[:16], ROOT/"timing"/sig[:16]
    if action in ("check", "bench"):
        import repeat_checks
        timing.mkdir(parents=True, exist_ok=True)
        with exclusive(timing):
            return repeat_checks.prepare(sys.modules[__name__], action, sig, timing)
    if action == "status":
        todo = available(folder, sig, SPEC)
        print(folder, "fits", sum(k not in todo for k in keys(SPEC)), "/", len(keys(SPEC)),
              "scores", sum(k not in todo for k in groups(SPEC)), "/", len(groups(SPEC)))
        return
    if action == "run":
        choice = io.read(timing/"selection.json")
        require(choice["signature"] == sig and choice["processes"] in SPEC["bench"]["processes"]
                and choice["checks"] == stable(io.read(timing/"checks.json"))
                and choice["timing"] == stable(io.read(timing/"timing.json")), "Selection mismatch")
        folder.mkdir(parents=True, exist_ok=True)
    with exclusive(folder):
        if action == "run":
            io.publish(folder/"manifest.json", man)
        require(io.read(folder/"manifest.json") == man, "Manifest mismatch")
        with Progress("Check receipts", 1) as bar:
            todo = available(folder, sig, SPEC)
            bar.advance()
        if action == "verify":
            require(not todo, "Incomplete run")
        elif todo:
            print(f"NATIVE-033 {sig[:16]} | {choice['processes']} processes | {folder}", flush=True)
            print("Saved fits", sum(k not in todo for k in keys(SPEC)), "/", len(keys(SPEC)),
                  "| scores", sum(k not in todo for k in groups(SPEC)), "/", len(groups(SPEC)), flush=True)
            with Progress("Kernel setup", 1) as bar:
                warm()
                bar.advance()
            with executor("processes", choice["processes"]) as pool:
                run(folder, sig, SPEC, pool, todo, choice["weights"])
        if action == "run" and not (folder/"summary.json").exists():
            finish(folder, sig, SPEC, False)
        result = finish(folder, sig, SPEC, True)
        print(analysis.DECISIONS[result["decision"]])
        if result["arms"]:
            for k in ("J", "E", "B", "I", "T", "delta"):
                print(k, "{value:.4f} [{low:.4f}, {high:.4f}]".format(**result["arms"]["local1"][k]))
        print("Verified", folder/"report.md", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "bench", "status", "run", "verify"))
    try:
        execute(parser.parse_args().action)
    except KeyboardInterrupt:
        sys.exit("Interrupted. Run the same command to resume from completed receipts.")
    except Exception as exc:
        print("FAILED:", exc, file=sys.stderr)
        raise
