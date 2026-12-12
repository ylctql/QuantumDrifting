"""NATIVE-021. check / bench use disjoint teachers, run / verify use sealed pairings."""
import argparse
from contextlib import contextmanager
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tempfile
import time

import reupload_suite as prior  # fixes BLAS threads via shared_comparison
import numpy as np
from shared_circuits import CELLS, rng_for, circuits
from shared_scoring import teacher_for
from shared_training import bell_success, train as train_a
from graph_reupload import GraphReupload
from reupload import energy
from reupload_controls import Control, fit, common_prefix
from reupload_breakdown import components, markdown, summarize

io = prior.io
SPEC = io.read(io.ROOT/"research/protocols/NATIVE-021.json")
BASE = io.ROOT/"runs"/SPEC["card"]
CAPS = list(map(str,SPEC["caps"]))
ARMS = SPEC["arms"]


@contextmanager
def progress(stage,total,skip=0):
    tty = sys.stderr.isatty()
    t0 = time.perf_counter()
    last = t0-60
    count = skip
    def tick(step=0,status=""):
        nonlocal count,last
        count += step
        now = time.perf_counter()
        if not status and now-last < (.6 if tty else 30):
            return
        last = now
        elapsed = now-t0
        msg = f"{stage}  {count}/{total}  {elapsed:.1f}s"
        if skip:
            msg += f"  已恢复 {skip}"
        if status:
            msg += "  "+status
        elif skip<count<total and count-skip>=6:
            msg += f"  ETA ~{elapsed*(total-count)/(count-skip):.0f}s"
        print(("\r"+msg.ljust(90)) if tty else msg,file=sys.stderr,
              end="\n" if status or not tty else "",flush=True)
    tick()
    try:
        yield tick
        if count!=total:
            raise ValueError("Stage incomplete")
    except BaseException:
        tick(status="中断或失败")
        raise
    tick(status="完成")


def inputs():
    jobs,old = prior.inputs()
    root = io.ROOT/"runs/NATIVE-019"/SPEC["parent"][:16]
    sig = io.digest(io.canonical(old))
    if sig!=SPEC["parent"] or io.read(root/"manifest.json")!=old:
        raise ValueError("NATIVE-019 source changed")
    aroot = io.ROOT/"runs/NATIVE-014"/old["parent"][:16]/"variance"
    refs, pairs, results = {}, [], []
    with progress("核验 R 存档与截止点",len(jobs)) as tick:
        for j in jobs:
            r = prior.read_one(root,sig,j)
            results.append(r)
            key,seed = j["key"],j["seed"]
            n = CELLS[seed[1]][1]
            ak, = [k for k in j["refs"] if "-k4-" in k]
            a4 = io.read(aroot/(ak+".json"))["body"]
            if io.digest(io.canonical(a4))!=j["refs"][ak]:
                raise ValueError("Changed A checkpoint")
            model = GraphReupload(n,rng=rng_for(*seed,19,1))
            np.testing.assert_array_equal(model.theta,r["initial"])
            points = {}
            for b in CAPS:
                limit = r["archived"][b]["4"]["inverse"]
                a = [x for x in a4["curve"] if x["paid"]["inverse"]<=int(b)][-1]
                pt = r["curve"][str(limit)]
                if a["paid"]!=r["archived"][b]["4"] or not 0<pt["paid"]["inverse"]<=limit:
                    raise ValueError("Inconsistent parent budget")
                points[b] = dict(limit=limit,target=len(common_prefix(seed,n,pt["updates"])),
                                 A_steps=a["updates"],R_steps=pt["updates"],R_paid=pt["paid"]["inverse"],
                                 A=r["scores"][b]["A4"],R=r["scores"][b]["matched4"])
            pairs.append(dict(key=key,seed=seed,config=j["config"],points=points))
            refs[key] = io.digest(io.canonical(r))
            tick(1)
        if prior.summarize(results,sig)!=io.read(root/"comparison.json"):
            raise ValueError("Archived summary changed")
        if len(pairs)!=40 or len(ARMS)*sum(j["points"][CAPS[-1]]["limit"] for j in pairs)!=SPEC["reads"]:
            raise ValueError("Invalid study size")
    meta = dict(card=SPEC["card"],split="dev",parent=sig,receipts=refs,
                files={f:io.digest((io.ROOT/f).read_bytes()) for f in SPEC["inputs"]})
    return pairs,meta


def evaluate(j):
    seed,arm = j["seed"],j["arm"]
    limits = [p["limit"] for p in j["points"].values()]
    targets = [p["target"] for p in j["points"].values()] if arm=="H" else []
    teacher = teacher_for(*seed[:3])
    start = time.perf_counter()
    run = fit(teacher,seed,j["config"],arm,limits,targets)
    mid = time.perf_counter()
    scores = {}
    for b,p in j["points"].items():
        def measure(m):
            return energy(seed,prior.SPEC["score_offset"]+int(b),prior.SPEC["panel"],m)
        def score(w):
            return measure(Control(teacher.n,seed,arm,w))
        point = run["curve"][str(p["limit"])]
        s = dict(final=score(point["weights"]),initial=score(run["initial"]))
        if arm=="D":
            s["anchor_initial"] = measure(Control(teacher.n,seed,"A"))
        if arm=="H":
            s["anchor_initial"] = measure(GraphReupload(teacher.n,rng=rng_for(*seed,19,1)))
            if str(p["target"]) in run["prefixes"]:
                s["prefix"] = score(run["prefixes"][str(p["target"])]["weights"])
        scores[b] = s
    return dict(**run,scores=scores),dict(train=mid-start,score=time.perf_counter()-mid)


def validate(j,r):
    seed,arm = j["seed"],j["arm"]
    fam,n = CELLS[seed[1]]
    model = Control(n,seed,arm)
    np.testing.assert_array_equal(model.w,r["initial"])
    coeff = {"phase":0,"bank":16*(n-1),"control":16*(n-1),"mixed":2,
             "exchange":None,"pauli":0}[fam]

    def bill(row):
        p,q,total = row["teacher"],row["student"],row["inverse"]
        if not (min(p,q)>=0 and p+q==total and 0<=row["max_replay"]<=128 and row["rejected"]>=0
                and row["student_cx"]==4*(n-1)*(q+total) and row["bell_cx"]==2*n*total
                and row["teacher_cx"]==(None if coeff is None else coeff*p)
                and row["encoding_gates"]==model.positions*(q+total)):
            raise ValueError("Invalid resource bill")
        return total

    def snapshot(row):
        if not 0<=row["updates"]<=len(r["order"]) or np.shape(row["weights"])!=model.w.shape:
            raise ValueError("Invalid model")
        return bill(row["paid"])

    limits = [p["limit"] for p in j["points"].values()]
    if (bill(r["executed"])!=max(limits) or set(r["curve"])!=set(map(str,limits))
        or r["curve"][str(max(limits))]["updates"]!=len(r["order"]) or set(r["scores"])!=set(CAPS)):
        raise ValueError("Wrong budget")
    want = []
    perms = rng_for(*seed,4)
    while len(want)<len(r["order"]):
        want.extend(model.order(perms).tolist())
    if want[:len(r["order"])]!=r["order"]:
        raise ValueError("Gate visiting order changed")
    expected = set()
    last = visits = 0
    for b in CAPS:
        pt = j["points"][b]
        row = r["curve"][str(pt["limit"])]
        used = snapshot(row)
        if not (last<=used<=pt["limit"] and visits<=row["updates"]):
            raise ValueError("Cutoff mismatch")
        last,visits = used,row["updates"]
        keys = {"final","initial"}
        if arm!="S":
            keys.add("anchor_initial")
        if arm=="H":
            target = pt["target"]
            if target<=len(r["order"]):
                expected.add(str(target))
                keys.add("prefix")
                sub = r["prefixes"][str(target)]
                if (sub["updates"]!=target or snapshot(sub)>max(limits)
                    or r["order"][:target]!=common_prefix(seed,n,pt["R_steps"])):
                    raise ValueError("Non-Y subsequence mismatch")
                if visits==target and sub!=row:
                    raise ValueError("Same number of steps, different model")
        if set(r["scores"][b])!=keys or any(len(s)!=2 for s in r["scores"][b].values()):
            raise ValueError("Missing held-out panel")
    if set(r["prefixes"])!=expected:
        raise ValueError("Unexpected prefix")
    io.canonical(r)


def name(j):
    return j["key"]+"-"+j["arm"]


def run_one(args):
    folder,sig,j = args
    result,perf = evaluate(j)
    validate(j,result)
    body = dict(signature=sig,job=j,result=result)
    file = folder/(name(j)+".json")
    io.publish(file,dict(body=body,sha256=io.digest(io.canonical(body))))
    perf.update(bytes=file.stat().st_size,reads=result["executed"]["inverse"],
                arm=j["arm"],cell=j["seed"][1])
    if j["seed"][0]==SPEC["bench_seed"]:
        try:
            import psutil
            mem = psutil.Process().memory_info()
            perf["peak"] = getattr(mem,"peak_wset",mem.rss)
        except ImportError:
            perf["peak"] = None
    return perf


def read_one(folder,sig,j):
    obj = io.read(folder/(name(j)+".json"))
    body = obj["body"]
    if (body["signature"]!=sig or body["job"]!=j or
        io.digest(io.canonical(body))!=obj["sha256"]):
        raise ValueError("Bad record "+name(j))
    validate(j,body["result"])
    return body["result"]


def collect(folder,sig,jobs,stage,verify=False):
    start = time.perf_counter()
    todo,stats = [],[]
    with progress("检查收据",len(jobs)) as tick:
        for j in jobs:
            if verify or (folder/(name(j)+".json")).exists():
                read_one(folder,sig,j)
            else:
                todo.append((folder,sig,j))
            tick(1)
    if todo:
        with progress(stage,len(jobs),len(jobs)-len(todo)) as tick:
            with mp.get_context("spawn").Pool(min(len(todo),SPEC["workers"])) as pool:
                it = pool.imap_unordered(run_one,todo)
                while len(stats)<len(todo):
                    try:
                        stats.append(it.next(timeout=.55))
                        tick(1)
                    except mp.TimeoutError:
                        tick()
    with progress("复核完整收据",len(jobs)) as tick:
        results = {}
        for j in jobs:
            results[name(j)] = read_one(folder,sig,j)
            tick(1)
    return results,stats,time.perf_counter()-start

def check(pairs):
    charges = 0
    max_error = 0.
    max_grad = 0.
    with progress("模型恒等式、回传与预算切点",10) as tick:
        for i,(_,n) in enumerate(CELLS):
            seed = (SPEC["check_seed"],i,0,0)
            cfg = next(j["config"] for j in pairs if j["seed"][1]==i)
            teacher = teacher_for(*seed[:3])
            rnd = rng_for(*seed,11)
            z = rnd.random((5,3))
            d,s,h = [Control(n,seed,a) for a in ARMS]
            r = GraphReupload(n,rng=rng_for(*seed,19,1))
            r.theta[r.gain[np.arange(r.positions)%r.width<n]] = 0.
            exact = r.unitary(r.angles(np.sqrt(3)*(2*z-1)))
            max_error = max(max_error,float(np.max(abs(exact-circuits(h.forward(z)[0],n)))))
            projected = Control(n,seed,"D")
            projected.w[:] = 0.
            projected.w[0] = np.sqrt(2)*s.w[0]
            projected.w[s.route+1,np.arange(s.positions)] = np.sqrt(2)*s.w[1]
            max_error = max(max_error,float(np.max(abs(projected.forward(z)[0]-s.forward(z)[0]))))
            for model in (d,s,h):
                for pos in (0,n,model.positions-1):
                    a,jac = model.forward(z,pos)
                    pair = np.zeros(model.positions)
                    pair[pos] = np.pi/2
                    shift = [bell_success(circuits(a+sign*pair,n),exact,False) for sign in (1,-1)]
                    w = rnd.normal(size=len(model.w))
                    pred = (shift[0]-shift[1])*(jac@w)/2
                    before = model.w[:,pos].copy()
                    def prob(sign):
                        model.w[:,pos] = before+sign*1e-5*w
                        return bell_success(circuits(model.forward(z)[0],n),exact,False)
                    max_grad = max(max_grad,float(np.max(abs(pred-(prob(1)-prob(-1))/2e-5))))
                    model.w[:,pos] = before
                first = fit(teacher,seed,cfg,model.arm,[2048,4096],[1])
                short = fit(teacher,seed,cfg,model.arm,[2048])
                charges += first["executed"]["inverse"]+short["executed"]["inverse"]
                if first["curve"]["2048"]!=short["curve"]["2048"]:
                    raise ValueError("Passive checkpoint mismatch")
                if model.arm=="H":
                    seq = common_prefix(seed,n,2*r.positions)
                    if first["order"]!=seq[:len(first["order"])]:
                        raise ValueError("Shared subsequence mismatch")
                    if first["prefixes"]["1"]["updates"]!=1:
                        raise ValueError("Missing step checkpoint")
            if i==0:
                base,bill,_ = train_a(teacher,"shared","qdm",4,cfg,seed,[2048])
                end = base[0]["paid"]["inverse"]
                repeat = fit(teacher,seed,cfg,"A",[end])
                last = repeat["curve"][str(end)]
                if last["updates"]!=base[0]["updates"]:
                    raise ValueError("A4 step mismatch")
                max_error = max(max_error,float(np.max(abs(np.asarray(last["weights"])-base[0]["weights"]))))
                charges += bill["inverse"]+repeat["executed"]["inverse"]
            tick(1)
    if max_error>1e-11 or max_grad>1e-6 or charges>262144:
        raise ValueError((max_error,max_grad,charges))
    print("check passed",dict(reads=charges,matrix_and_A4=max_error,gradient=max_grad))


def make_jobs(pairs):
    return [dict(p,arm=arm) for p in pairs for arm in ARMS]


def projection(pairs,stats,elapsed):
    # Isolate the fixed cost of scoring, then model six-worker list scheduling.
    def schedule(tasks):
        loads = [0.]*SPEC["workers"]
        for cost in tasks:
            idx = loads.index(min(loads))
            loads[idx] += cost
        return max(loads)
    samples = {(r["cell"],r["arm"],r["reads"]):r for r in stats}
    baseline = [schedule([samples[c,a,k]["train"]+samples[c,a,k]["score"]
                         for c in sorted(range(10),key=lambda i:-CELLS[i][1])
                         for a in ARMS for k in SPEC["bench_caps"]])]
    fixed = max(0.,elapsed-baseline[0])
    estimates = []
    approx_bytes = 0
    for k in SPEC["bench_caps"]:
        times = []
        for j in make_jobs(pairs):
            c = j["seed"][1]
            rec = samples[c,j["arm"],k]
            limit = j["points"][CAPS[-1]]["limit"]
            times.append(rec["train"]*limit/k+rec["score"])
            if k==max(SPEC["bench_caps"]):
                approx_bytes += rec["bytes"]+int(10*limit/650)
        estimates.append(round(fixed+schedule(times),2))
    return dict(wall_seconds=estimates,bench_elapsed=round(elapsed,3),fixed_seconds=round(fixed,3),
                train_reads=sum(r["reads"] for r in stats),formal_reads=SPEC["reads"],
                largest_worker_bytes=max(r["peak"] or 0 for r in stats),estimated_receipt_bytes=approx_bytes)


def benchmark(pairs,sig):
    # Four synthetic instances per cell are not needed for timing. Use two.
    jobs = []
    for i in sorted(range(10),key=lambda i:-CELLS[i][1]):
        cfg = next(j["config"] for j in pairs if j["seed"][1]==i)
        n = CELLS[i][1]
        for a in ARMS:
            for idx,cap in enumerate(SPEC["bench_caps"]):
                seed = [SPEC["bench_seed"],i,idx,0]
                points = {}
                for b,limit in zip(CAPS,[cap//2,cap]):
                    steps = max(1,limit//1500)
                    points[b] = dict(limit=limit,R_steps=steps,target=len(common_prefix(seed,n,steps)))
                jobs.append(dict(seed=seed,key=f"bench-{i}-{idx}",points=points,config=cfg,arm=a))
    BASE.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=BASE) as tmp:
        folder = Path(tmp)
        saved,stats,elapsed = collect(folder,sig,jobs,"协议外短测与重评分")
        replay,additional,_ = collect(folder,sig,jobs,"恢复测试")
        if saved!=replay or additional or len(stats)!=60:
            raise ValueError("Recovery check failed")
        if any(len(r["prefixes"])==0 for k,r in saved.items() if k.endswith("-H")):
            raise ValueError("No prefix measured during timing")
    plan = projection(pairs,stats,elapsed)
    print("Timing projections",plan)
    bench = BASE/"timing"
    bench.mkdir(exist_ok=True)
    target = bench/(sig[:16]+f"-{time.time_ns()}.json")
    io.publish(target,dict(signature=sig,projection=plan,samples=stats))
    print(target)


def publish_text(file,content):
    if file.exists():
        if file.read_text(encoding="utf8")!=content:
            raise ValueError("Existing report differs")
        return
    with tempfile.NamedTemporaryFile(mode="w",dir=file.parent,encoding="utf8",delete=False) as out:
        out.write(content)
        temp = Path(out.name)
    try:
        if os.name=="nt":
            os.rename(temp,file)
        else:
            os.link(temp,file)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["check","bench","run","verify"])
    action = parser.parse_args().action
    pairs,meta = inputs()
    sig = io.digest(io.canonical(meta))
    print("NATIVE-021",sig,flush=True)
    if action=="check":
        check(pairs)
        return
    if action=="bench":
        benchmark(pairs,sig)
        return
    folder = BASE/sig[:16]
    if action=="run":
        folder.mkdir(parents=True,exist_ok=True)
        io.publish(folder/"manifest.json",meta)
    if io.read(folder/"manifest.json")!=meta:
        raise ValueError("Source mismatch")
    results,_,elapsed = collect(folder,sig,make_jobs(pairs),"训练与评分",action=="verify")
    with progress("配对分解与报告核验",2) as tick:
        summary = summarize(pairs,results,SPEC,sig)
        old = io.read(io.ROOT/"runs/NATIVE-019"/SPEC["parent"][:16]/"comparison.json")
        for b in CAPS:
            arm = summary["budgets"][b]["suite"]["R-A"]
            if abs(arm["mean"]-old["budgets"][b]["suite"]["matched4"]["mean"])>1e-12:
                raise ValueError("Old endpoints do not reconcile")
        tick(1)
        report = markdown(summary)
        if action=="run":
            io.publish(folder/"comparison.json",summary)
            publish_text(folder/"comparison.md",report)
        if (io.read(folder/"comparison.json")!=summary or
            (folder/"comparison.md").read_text(encoding="utf8")!=report):
            raise ValueError("Regenerated summary mismatch")
        tick(1)
    print(summary["budgets"][CAPS[-1]]["decision"],f"{elapsed:.1f}s",folder/"comparison.md")


if __name__=="__main__":
    main()
