"""Post-hoc audit only. Reuse the two signed 032 panels without new training or test draws."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import sys
from statistics import median
from time import perf_counter

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0,str(ROOT/"research"))
import paired_regions as app
from paired_regions import Progress, io, stable, d, SPEC, rng_for, features, np
import psutil

SIG = stable(app.manifest())
RUN = app.ROOT/SIG[:16]
TIMING = app.ROOT/"timing"/SIG[:16]/"residual.json"
TSEED = 329243


def between(args):
    n, seed, t, w, v = args
    left,right = [features(rng_for(seed,n,t,611,j).random((64,3)),4) for j in (2,3)]
    a,b,x,y = left@w,left@v,right@w,right@v
    def c(i,j):
        return d.heldout(i,j,n,False)
    return c(a,x)+c(b,y)-c(a,y)-c(b,x)


def bench():
    if TIMING.exists():
        return
    jobs = []
    for n in SPEC["widths"]:
        for t in range(16):
            ws = rng_for(TSEED,n,t).normal(size=(2,4,6*n-2))
            jobs.append((n,TSEED,t,*ws))
    times = {k:[] for k in (1,4,8,12,16)}
    between(jobs[0])
    machine = psutil.Process()
    min_free = psutil.virtual_memory().available
    peak = 0
    with Progress("Paired-panel CPU timings",15) as bar:
        base = None
        for order in (list(times),list(reversed(times)),[8,12,4,16,1]):
            for k in order:
                start = perf_counter()
                with ThreadPoolExecutor(k) as ex:
                    values = list(ex.map(between,jobs))
                    peak = max(peak,machine.memory_info().rss)
                    min_free = min(min_free,psutil.virtual_memory().available)
                if base is None:
                    base = values
                assert values==base
                times[k].append(perf_counter()-start)
                bar.advance()
    pick = min(times,key=lambda k:median(times[k]))
    assert min_free>2*2**30
    io.publish(TIMING, dict(seed=TSEED, workers=pick, cases=len(jobs), seconds=times,
                            peak_rss=peak,free_min=min_free,digest=stable(base),
                            script=io.digest(Path(__file__).read_bytes()),parent=SIG))


def audit():
    timing = io.read(TIMING)
    assert SIG==timing["parent"] and timing["script"]==io.digest(Path(__file__).read_bytes())
    summary = io.read(RUN/"summary.json")
    assert summary["signature"]==SIG
    jobs, details = [], []
    for n,m,a,t in product(SPEC["widths"],SPEC["modes"],SPEC["alphas"],range(SPEC["teachers"])):
        states = [app.load(RUN,SIG,SPEC,(n,t,s,m,a)) for s in (0,1)]
        p,q = [v["points"]["total"][-1] for v in states]
        def contrast(x):
            return sum(v["C"]-v["wrong"] for v in x["panels"])/2
        jobs.append((n,SPEC["seed"],t,np.array(p["weights"]),np.array(q["weights"])))
        details.append(dict(n=n,mode=m,alpha=a,pair=t,N=contrast(p)+contrast(q),L=states[0]["gap"]))
    with Progress("Existing panels only",len(jobs)) as bar, ThreadPoolExecutor(timing["workers"]) as ex:
        for rec,h in zip(details,ex.map(between,jobs),strict=True):
            rec.update(H=h)
            bar.advance()
    flips = 1.-2.*((np.arange(2**16)[:,None] >> np.arange(16)) & 1)
    rows = []
    for n,m,a in product(SPEC["widths"],SPEC["modes"],SPEC["alphas"]):
        ds = [r for r in details if (r["n"],r["mode"],r["alpha"])==(n,m,a)]
        num,gap,student = (np.array([r[k] for r in ds]) for k in ["N","L","H"])
        j = num.sum()/gap.sum()
        base = next(x for x in summary["curves"] if (x["n"],x["mode"],x["alpha"],x["budget"])==(n,m,a,2**22))
        assert abs(base["J"]-j)<1e-12
        h = student.sum()/gap.sum()
        paired = rng_for(326243,n).integers(16,size=(10000,16))
        draws = 1+(student-2*num)[paired].sum(axis=1)/gap[paired].sum(axis=1)
        p = float(np.mean(abs(flips@num)>=abs(num.sum())-1e-13))
        rows.append(dict(n=n,mode=m,alpha=a,J=j,H_over_L=h,error=1+h-2*j,
                         interval=np.quantile(draws,[.025,.975]).tolist(),swap_p=p))
    result=dict(parent=SIG,script=timing["script"],stage="exploratory",new_training=0,
                new_panels=0,summary=rows,pairs=details)
    io.publish(OUT/"residual.json",result)
    assert result==io.read(OUT/"residual.json")
    for r in rows:
        print(r)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=["bench","audit"])
    if cli.parse_args().action=="bench":
        bench()
        print(io.read(TIMING))
    else:
        audit()
