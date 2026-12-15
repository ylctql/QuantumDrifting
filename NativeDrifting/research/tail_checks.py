"""Preflight only. Check the new estimands and compare CPU pools on isolated seeds."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import platform
import psutil
import repeat_checks as parent
import repeat_regions as old
from repeat_regions import Progress, io, np, pair, require, stable
import tail_analysis as stats


def algebra(cfg):
    # Orthogonal effects with one separate coordinate per start, schedule and draw.
    z = np.zeros((9,16))
    z[0,0] = 1.
    for k in range(8):
        z[1+k, [0,1,2+k//4,4+k//2,8+k]] = [.25,.5,.3,.4,.6]
    g = z @ z.T
    raw = old.analysis.components(g,2,4)
    raw.update(stats.components(g),D=0,R=0,teacher_probe=0,student_probe=0)
    out = stats.metrics(raw)
    truth = dict(J=.25, B=.8125, I=.09, S=.16, A=.36, V=.61, E=1.4225, A_minus_S=.2)
    err = max(abs(out[k]-v) for k,v in truth.items())
    require(err < 1e-10,"Nested moments")
    def band(low,high):
        return dict(low=low, high=high)
    good = dict(V=band(-.2,-.1), E=band(-.1,-.05), R=band(-.01,.005), J=band(-.005,.01))
    def decision(change, p=.9, j=band(.1,.15)):
        return stats.decide(cfg, change, j, {"half":.5, "last":p, "average":.7})
    require(decision(good) == "supported" and decision(good,.002) == "inspect_site"
            and decision(dict(good,V=band(-.1,0))) == "inconclusive"
            and decision(dict(good,E=band(.01,.02))) == "unsupported"
            and decision(dict(good,J=band(-.05,-.02))) == "unsupported"
            and decision(dict(good,R=band(.01,.03))) == "unsupported"
            and decision(good,j=band(-.1,0)) == "unsupported", "Acceptance logic")
    return float(err)


def check(app,cfg,sig,folder):
    small = dict(cfg,teachers=1,cap=16384,panel=8,probe=16,bootstrap=100)
    with Progress("Moments + reference fits",6) as bar:
        error = algebra(small)
        bar.advance()
        app.warm()
        bar.advance()
        base = (cfg["seed"],cfg["n"],0,0)
        stream = (*base,0)
        avg_err = 0.
        for arm in cfg["arms"]:
            for sign in (0,1):
                trace = []
                teacher = pair.teachers(cfg["teacher_seed"],cfg["n"],0)[sign]
                state = app.fit(small,teacher,base,stream,stream,sign,arm,trace)
                ref = old.fit(small,teacher,base,stream,sign,arm)
                require(all(state[k] == v for k,v in ref.items()),"033 endpoint changed")
                half = small["cap"]//2
                ref = old.fit(dict(small,cap=half),teacher,base,stream,sign,arm)
                require(all(ref[k] == state["half"][k] for k in ("updates","weights","paid")),
                        "Incorrect half-budget prefix")
                expected = np.mean([w for cost,w in trace if cost > half],axis=0)
                avg_err = max(avg_err,float(abs(expected-state["average"]).max()))
                exact = trace[len(trace)//2][0]
                boundary = app.fit(dict(small,cap=exact*2),teacher,base,stream,stream,sign,arm)
                require(boundary["half"]["paid"]["inverse"] == exact and
                        boundary["half"]["updates"] == len(trace)//2+1, "Exact cut")
                bar.advance()
    require(avg_err < 1e-10, "Average mismatch")
    with TemporaryDirectory(dir=folder) as tmp, app.executor("processes",2) as pool:
        target = Path(tmp)
        key = app.keys(small)[0]
        app.work(target,sig,small,key)
        states,rows = app.scan(target,sig,small)
        require(list(states) == [key] and not rows, "Partial resume")
        app.run(pool,target,sig,small,states,rows,{arm:1 for arm in cfg["arms"]})
        states,rows = app.scan(target,sig,small)
        require(len(states)==32 and len(rows)==6,"Incomplete smoke run")
        report = app.finish(target,sig,small,False)
        require(report == app.finish(target,sig,small,True),"Recomputing summaries")
        with Progress("Replay + binding tests",39) as bar:
            for k in app.keys(small):
                app.work(target,sig,small,k)
                bar.advance()
            for name,g in app.score_keys(small):
                old.work(target/name,sig,small,g,app.outputs(states,small,g,name))
                bar.advance()
            bad = old.path(target,key)
            data = io.read(bad)
            data["body"]["state"]["average"][0][0] += 1
            for rehash in (False,True):
                if rehash:
                    data["sha256"] = stable(data["body"])
                bad.write_bytes(io.canonical(data))
                try:
                    app.scan(target,sig,small)
                except ValueError:
                    pass
                else:
                    raise RuntimeError("Accepted stale score or corrupted fit")
            bar.advance()
    return dict(signature=sig, seed=cfg["seed"], algebra_error=error, average_error=avg_err,
                matches_033=4, half_checks=4, exact_cuts=4, trials=32, scores=6, budget=small["cap"],
                decision_checks=7, replay=True, resume=True, tamper=True, stale=True, digest=stable(report))


def trial(app,cfg,sig,folder,pool,workers,bar):
    small = dict(cfg,teachers=1,cap=cfg["bench"]["cap"],panel=cfg["bench"]["panel"])
    procs = [psutil.Process(pid) for pid in workers]+[psutil.Process()]
    peak, free = 0, psutil.virtual_memory().available
    def measured(fn, jobs):
        nonlocal peak,free
        start = perf_counter()
        futures = [pool.submit(fn,*job) for job in jobs]
        todo = set(futures)
        while todo:
            ready,todo = app.wait(todo,timeout=.1,return_when=app.FIRST_COMPLETED)
            for f in ready:
                f.result()
            bar.advance(len(ready))
            peak = max(peak,sum(p.memory_info().rss for p in procs))
            free = min(free,psutil.virtual_memory().available)
        return perf_counter()-start,[f.result() for f in futures]

    tw, fits = measured(app.work,[(folder,sig,small,k) for k in app.keys(small)])
    tic = perf_counter()
    states, _ = app.scan(folder,sig,small)
    bank = {a:app.outputs(states,small,(0,a),"average") for a in cfg["arms"]}
    rw = perf_counter()-tic
    # The scoring queue deliberately reuses the 32 short endpoints with 16 timing teachers.
    scoring = dict(cfg,panel=small["panel"])
    sw, panels = measured(old.work,[(folder,sig,scoring,g,bank[g[1]]) for g in app.groups(cfg)])
    require(free > 2*2**30 and len(fits)==len(panels)==32,"Resource or timing grid mismatch")
    n = len(workers)
    pred = parent.predict
    many = [v for j in range(0,len(fits),2) for _ in range(cfg["teachers"]) for v in fits[j:j+2]]
    train = pred(many,cfg["cap"]/small["cap"],n)+cfg["teachers"]*(rw+max(0,tw-pred(fits,1,n)))
    score = len(cfg["outputs"])*(pred(panels,(cfg["panel"]/small["panel"])**2,n)+max(0,sw-pred(panels,1,n)))
    return dict(processes=n, fits=fits, scores=panels, max_rss=peak, min_free=free,
                train_wall=tw, score_wall=sw, read_wall=rw, wall=tw+sw+rw,
                train_estimate=train, score_estimate=score, digest=stable([v["digest"] for v in fits+panels]))


def bench(app,cfg,sig,folder):
    spec = cfg["bench"]
    options = spec["processes"]
    info = dict(signature=sig, seed=cfg["seed"],platform=platform.platform(),cpu=platform.processor(),
                physical=psutil.cpu_count(False), logical=psutil.cpu_count(),cpu_load=psutil.cpu_percent(.25),
                disk_free=psutil.disk_usage(str(folder)).free,initial_memory=psutil.virtual_memory().available,
                startup={},runs=[])
    require(info["initial_memory"] > 10*2**30 and info["cpu_load"] < 60, "Wait for idle hardware")
    pools,workers = {},{}
    app.warm()
    with ExitStack() as stack, Progress("Warm pools + matched trials",len(options)*(1+64*spec["rounds"])) as bar:
        for n in options:
            require(psutil.virtual_memory().available > 5*2**30, "Memory headroom")
            before = {p.pid for p in psutil.Process().children()}
            tic = perf_counter()
            pool = pools[n] = stack.enter_context(app.executor("processes",n))
            jobs = [pool.submit(app.warm) for _ in range(n)]
            for job in jobs:
                job.result()
            info["startup"][str(n)] = perf_counter()-tic
            workers[n] = {p.pid for p in psutil.Process().children()}-before
            require(len(workers[n]) == n, "Worker inventory changed")
            bar.advance()
        for i in range(spec["rounds"]):
            for n in options[i:]+options[:i]:
                with TemporaryDirectory(dir=folder) as tmp:
                    r = trial(app,cfg,sig,Path(tmp),pools[n],workers[n],bar)
                r.update(round=i+1,estimate=info["startup"][str(n)]+r["train_estimate"]+r["score_estimate"])
                info["runs"].append(r)
                require(r["digest"] == info["runs"][0]["digest"],"Different snapshots, scores or bills")
    return info


def prepare(app,action,sig,folder):
    root = app.SPEC["check_seed" if action=="check" else "timing_seed"]
    cfg = dict(app.SPEC,seed=root,teacher_seed=root)
    if action=="check":
        checks = check(app,cfg,sig,folder)
        io.publish(folder/"checks.json",checks)
        print(checks)
        return
    checks = io.read(folder/"checks.json")
    require(checks["signature"]==sig,"Check this version first")
    path = folder/"timing.json"
    if not path.exists():
        io.publish(path,bench(app,cfg,sig,folder))
    timing = io.read(path)
    require(timing["signature"]==sig,"Invalid timing")
    choice = parent.choose(cfg,sig,timing,checks)
    io.publish(folder/"selection.json",choice)
    print(choice)
