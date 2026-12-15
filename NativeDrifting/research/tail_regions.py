"""NATIVE-034: matched tail-averaged coefficients and three nested sources of variability."""
import argparse
from concurrent.futures import FIRST_COMPLETED, wait
import sys
from time import perf_counter

# The signed backend sets all numerical libraries to one thread before importing NumPy.
import repeat_regions as old
from repeat_regions import (Progress, d, exclusive, executor, host, io, np, pair, require,
                            rng_for, stable, keys, members, groups)
import tail_analysis as analysis

SPEC = io.read(io.ROOT/"research/protocols/NATIVE-034.json")
ROOT = io.ROOT/"runs"/SPEC["card"]


def manifest():
    base = old.manifest()
    require(stable(base) == SPEC["parent_sha256"] and SPEC["teacher_seed"] == old.SPEC["teacher_seed"],
            "Expected original 033 backend")
    require((SPEC["starts"], SPEC["schedules"], SPEC["draws"], SPEC["repeats"]) == (2,2,2,4),
            "Three binary levels required")
    return dict(card=SPEC["card"], split=SPEC["split"], parent=base,
                files={k: io.digest(io.project_file(k).read_bytes()) for k in SPEC["files"]})


def fit(cfg, teacher, base, schedule, draws, sign, arm, trace=None):
    """Schedule RNGs never depend on the number of rejected events. No averaging feedback."""
    n, cap = cfg["n"], cfg["cap"]
    w = d.models((*base, 91), n)[1].weights
    order_rng = rng_for(*schedule, 93)
    streams = [rng_for(*schedule, 94)]+[rng_for(*draws, 95, sign, j) for j in range(5)]
    first, second, total = (np.zeros_like(w) for _ in range(3))
    counts = np.zeros((2, len(d.FIELDS)), np.int64)
    left, width, t = cap, w.shape[1], 0
    half = None
    while left:
        if t % width == 0:
            order = order_rng.permutation(width)
        j = int(order[t % width])
        before = counts.copy()
        args = (1., *streams, left, counts)
        if arm == "site1":
            rem, g = pair.site_step(teacher, w, n, j, *args)
        else:
            rem, g = d.step(teacher, w, n, j, True, *args)
        if rem < 0:
            break
        if half is None and cap-rem > cap//2:
            half = dict(weights=w.tolist(), updates=t, paid=d.charge(before,n), crossed_at=cap-rem)
        first[:, j] = .9*first[:, j]+.1*g
        second[:, j] = .999*second[:, j]+.001*g*g
        age = t//width+1
        w[:, j] += cfg["rate"]*(first[:, j]/(1-.9**age))/(np.sqrt(second[:, j]/(1-.999**age))+1e-8)
        left, t = rem, t+1
        if half is not None:
            total += w
        if trace is not None:
            trace.append((cap-left,w.copy()))
    require(half is not None, "Empty averaging window")
    paid = d.charge(before if left else counts, n)
    count = t-half["updates"]
    return dict(weights=w.tolist(), updates=t, paid=paid, tail=cap-paid["inverse"],
                executed=d.charge(counts, n), half=half, average=(total/count).tolist(), count=count)


def train(cfg, key):
    tid, arm, i, index, sign = key
    s, r = divmod(index, cfg["draws"])
    teacher = pair.teachers(cfg["teacher_seed"], cfg["n"], tid)[sign]
    base = (cfg["seed"], cfg["n"], tid, i)
    return fit(cfg, teacher, base, (*base, s), (*base, s, r), sign, arm)


def load_fit(folder, sig, cfg, key):
    obj = old.load(folder, sig, cfg, key)
    h = obj["half"]
    host.check_bill(cfg["n"], h["paid"], 1, h["updates"])
    require(h["paid"]["inverse"] <= cfg["cap"]//2 < h["crossed_at"] <= obj["paid"]["inverse"]
            and obj["count"] == obj["updates"]-h["updates"] > 0, "Incorrect half-budget cut")
    for w in (h["weights"], obj["average"]):
        require(np.shape(w) == (4, 6*cfg["n"]-2) and np.isfinite(w).all(), "Bad snapshot")
    return obj


def work(folder, sig, cfg, key):
    tic = perf_counter()
    state = train(cfg, key)
    old.audit_fit(cfg, key, state)
    mid = perf_counter()
    body = dict(signature=sig, key=list(key), state=state)
    io.publish(old.path(folder,key), dict(sha256=stable(body), body=body))
    require(load_fit(folder,sig,cfg,key) == state, "Non-deterministic receipt")
    return dict(key=key, digest=stable(state), compute=mid-tic, receipt=perf_counter()-mid)


def outputs(states, cfg, group, name):
    def get(o):
        return o["weights"] if name == "last" else o["half"]["weights"] if name == "half" else o["average"]
    return [get(states[k]) for k in members(cfg, group)]


def score_keys(cfg):
    return [(a,g) for a in cfg["outputs"] for g in groups(cfg)]


def scan(folder, sig, cfg):
    states, rows = {}, {}
    for k in keys(cfg):
        if old.path(folder,k).exists():
            states[k] = load_fit(folder,sig,cfg,k)
    for name,g in score_keys(cfg):
        if old.path(folder/name,g).exists():
            panel = old.load(folder/name,sig,cfg,g)
            if all(k in states for k in members(cfg,g)):
                require(stable(outputs(states,cfg,g,name)) == panel["inputs"], "Stale panel")
                rows[*g,name] = analysis.row(cfg,panel)
    return states, rows


def run(pool, folder, sig, cfg, states, rows, cost):
    todo = [k for k in keys(cfg) if k not in states]
    if todo:
        with Progress("Train + average",len(keys(cfg)),len(states),sum(cost[k[1]] for k in todo)) as bar:
            jobs = {pool.submit(work,folder,sig,cfg,k): k for k in todo}
            try:
                while jobs:
                    ready, _ = wait(jobs, timeout=.4, return_when=FIRST_COMPLETED)
                    for f in ready:
                        f.result()
                        k = jobs.pop(f)
                        states[k] = load_fit(folder,sig,cfg,k)
                        bar.advance(weight=cost[k[1]])
                    bar.show()
            finally:
                for f in jobs:
                    f.cancel()
    with Progress("Score matched outputs",len(score_keys(cfg)),len(rows)) as bar:
        for name in cfg["outputs"]:
            (folder/name).mkdir(exist_ok=True)
            tasks = {g:outputs(states,cfg,g,name) for g in groups(cfg) if (*g,name) not in rows}
            old.batch(pool,folder/name,sig,cfg,tasks,bar)


def finish(folder, sig, cfg, verify):
    with Progress("Audit and compare",3) as bar:
        states, rows = scan(folder,sig,cfg)
        require(len(states)==len(keys(cfg)) and len(rows)==len(score_keys(cfg)), "Incomplete run")
        bar.advance()
        bills = []
        for k,state in states.items():
            entry = old.resource(k,state)
            h = state["half"]
            entry.update(schedule=k[3]//2, draw=k[3]%2, half_updates=h["updates"],
                         half_paid=h["paid"]["inverse"], first_in_average=h["crossed_at"],
                         average_count=state["count"])
            bills.append(entry)
        totals = dict(trajectories=len(bills))
        for field in list(bills[0])[5:]:
            if field in ("schedule","draw","first_in_average"):
                continue
            totals[field] = (max if field.endswith("_peak") else sum)(b[field] for b in bills)
        require(totals["inverse"] == len(bills)*cfg["cap"], "Wrong read count")
        report = analysis.summarize(cfg,rows)
        report.update(signature=sig,split=cfg["split"],resources=totals,
                      panels=len(rows), kernel_evaluations=len(rows)*18**2*cfg["panel"]**2)
        bar.advance()
        records = [dict(teacher_id=t,arm=a,output=o,**v) for (t,a,o),v in rows.items()]
        for name,content in [("resources.csv",host.analysis.csv_bytes(bills)),
                             ("pairs.csv",host.analysis.csv_bytes(records)),
                             ("report.md",analysis.report_text(report))]:
            f = folder/name
            if not verify and not f.exists():
                host.analysis.write_file(f,content)
            require(f.read_bytes()==content,"Output mismatch "+name)
        if not verify:
            io.publish(folder/"summary.json",report)
        require(io.read(folder/"summary.json")==report,"Summary mismatch")
        bar.advance()
    return report


def warm():
    cfg = dict(SPEC, seed=SPEC["check_seed"], teacher_seed=SPEC["check_seed"],
               cap=8192, panel=3, probe=3)
    weights = [train(cfg,(0,a,0,0,0))["weights"] for a in cfg["arms"]]
    old.analysis.score(cfg,0,weights)
    return host.os.getpid()


def execute(action):
    man = manifest()
    sig = stable(man)
    folder, timing = ROOT/sig[:16], ROOT/"timing"/sig[:16]
    if action in ("check","bench"):
        import tail_checks
        timing.mkdir(parents=True,exist_ok=True)
        with exclusive(timing):
            return tail_checks.prepare(sys.modules[__name__],action,sig,timing)
    if action == "run":
        choice = io.read(timing/"selection.json")
        require(choice["signature"] == sig and choice["processes"] in SPEC["bench"]["processes"]
                and choice["checks"] == stable(io.read(timing/"checks.json"))
                and choice["timing"] == stable(io.read(timing/"timing.json")), "Selection mismatch")
        folder.mkdir(parents=True,exist_ok=True)
    if action == "status":
        states, rows = scan(folder,sig,SPEC)
        print(folder, "fits",len(states),"/",len(keys(SPEC)),"scores",len(rows),"/",len(score_keys(SPEC)))
        return
    with exclusive(folder):
        if action == "run":
            io.publish(folder/"manifest.json",man)
        require(io.read(folder/"manifest.json")==man,"Manifest mismatch")
        if action == "run":
            with Progress("Check prior receipts",1) as bar:
                states, rows = scan(folder,sig,SPEC)
                bar.advance()
            print(folder, "|",choice["processes"],"workers | saved fits",len(states),"/",len(keys(SPEC)),
                  "| scores",len(rows),"/",len(score_keys(SPEC)),flush=True)
            if len(rows) != len(score_keys(SPEC)):
                with Progress("Kernel setup",1) as bar:
                    warm()
                    bar.advance()
                with executor("processes",choice["processes"]) as pool:
                    run(pool,folder,sig,SPEC,states,rows,choice["weights"])
            if not (folder/"summary.json").exists():
                finish(folder,sig,SPEC,False)
        report = finish(folder,sig,SPEC,True)
        print(analysis.LABELS[report["decision"]])
        if report["arms"]:
            a = report["arms"]["local1"]
            for name in ("average_minus_last","last_minus_half"):
                print(name)
                for k in ("V","E","J","R","B"):
                    print(k,"{value:+.4f} [{low:+.4f}, {high:+.4f}]".format(**a[name][k]))
            print("last A-S","{value:+.4f} [{low:+.4f}, {high:+.4f}]".format(**a["last"]["A_minus_S"]))
        print("Verified",folder/"report.md",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check","bench","status","run","verify"))
    try:
        execute(parser.parse_args().action)
    except KeyboardInterrupt:
        sys.exit("Interrupted. Repeat the same command to resume.")
    except Exception as exc:
        print("FAILED:",exc,file=sys.stderr)
        raise
