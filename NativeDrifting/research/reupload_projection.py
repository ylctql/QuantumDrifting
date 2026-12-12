"""NATIVE-022. Execute from any directory. No fitting on the archived arms."""
import argparse
import multiprocessing as mp
from pathlib import Path
import tempfile
import time

import reupload_bridge as parent  # pins numerical threads before importing NumPy
import numpy as np
from shared_circuits import CELLS, rng_for, circuits
from shared_scoring import teacher_for
from shared_training import bell_success
from reupload import energy
from reupload_controls import Control
from fixed_projection import Projection, DIRECTIONS, uniformize, fit
from projection_report import summarize, markdown, decision

io, progress = parent.io, parent.progress
SPEC = io.read(io.ROOT/"research/protocols/NATIVE-022.json")
BASE = io.ROOT/"runs"/SPEC["card"]
CAPS = list(map(str,SPEC["caps"]))
ARMS = SPEC["arms"]
PANELS = parent.prior.SPEC


def inputs():
    pairs, manifest = parent.inputs()
    sig = io.digest(io.canonical(manifest))
    folder = parent.BASE/sig[:16]
    if (sig!=SPEC["parent"] or io.read(folder/"manifest.json")!=manifest
            or CAPS!=parent.CAPS or SPEC["split"]!="dev"):
        raise ValueError("Incompatible parent")
    runs,_,_ = parent.collect(folder,sig,parent.make_jobs(pairs),"021",verify=True)
    with progress("核验两档旧评分与预算",2) as tick:
        archived = parent.summarize(pairs,runs,parent.SPEC,sig)
        if (io.read(folder/"comparison.json")!=archived or
            (folder/"comparison.md").read_text(encoding="utf8")!=parent.markdown(archived)):
            raise ValueError("NATIVE-021 summary mismatch")
        tick(1)
        plan = []
        for j in pairs:
            points = {b:dict(limit=p["limit"]) for b,p in j["points"].items()}
            plan.append(dict(key=j["key"],seed=j["seed"],config=j["config"],points=points))
        if (len(ARMS)*sum(p["points"][CAPS[-1]]["limit"] for p in plan)!=SPEC["reads"]
                or {tuple(j["seed"]) for j in plan}!=
                {(140333,i,t,0) for i in range(10) for t in range(4)}):
            raise ValueError("Teacher pairing or budget mismatch")
        meta = dict(card=SPEC["card"],split="dev",parent=sig,
                    archive=io.digest(io.canonical(archived)),
                    receipts={k:io.digest(io.canonical(v)) for k,v in runs.items()},
                    files={f:io.digest((io.ROOT/f).read_bytes()) for f in SPEC["inputs"]})
        tick(1)
    return plan,archived,meta


def jobs(pairs):
    # Alternate sizes throughout the queue so throughput estimates are meaningful.
    return [dict(j,arm=a) for j in sorted(pairs,key=lambda p:(p["seed"][2],-CELLS[p["seed"][1]][1]))
            for a in ARMS]


def evaluate(j):
    start = time.perf_counter()
    seed,a = j["seed"],j["arm"]
    teacher = teacher_for(*seed[:3])
    run = fit(teacher,seed,j["config"],a,[p["limit"] for p in j["points"].values()])
    mid = time.perf_counter()
    run["scores"] = {}
    for b,p in j["points"].items():
        def score(weights):
            model = Projection(teacher.n,seed,a,weights)
            return energy(seed,PANELS["score_offset"]+int(b),PANELS["panel"],model)
        weights = run["curve"][str(p["limit"])]["weights"]
        run["scores"][b] = dict(initial=score(run["initial"]),final=score(weights))
    return run,dict(train=mid-start,score=time.perf_counter()-mid)


def validate(j,r):
    seed,arm = j["seed"],j["arm"]
    fam,n = CELLS[seed[1]]
    ref = Control(n,seed,"S" if arm=="T" else "H")
    np.testing.assert_array_equal(ref.w/np.sqrt(2.) if arm=="T" else ref.w,r["initial"])
    order_model = Control(n,seed,"S" if arm in ("T","I") else "H")
    order,rng = [],rng_for(*seed,4)
    while len(order)<len(r["order"]):
        order.extend(order_model.order(rng).tolist())
    if order[:len(r["order"])]!=r["order"]:
        raise ValueError("Unexpected visit sequence")
    coeff = {"phase":0,"bank":16*(n-1),"control":16*(n-1),
             "mixed":2,"exchange":None,"pauli":0}[fam]

    def check_bill(b):
        p,q,total = b["teacher"],b["student"],b["inverse"]
        if not (p+q==total and min(p,q,b["rejected"],*b["handles"])>=0 and len(b["handles"])==2
                and 0<=b["max_replay"]<=128 and b["bell_cx"]==2*n*total
                and b["student_cx"]==ref.cx*(q+total) and b["encoding_gates"]==ref.positions*(q+total)
                and b["teacher_cx"]==(None if coeff is None else coeff*p)):
            raise ValueError("Invalid bill")
        return total

    caps = [j["points"][b]["limit"] for b in CAPS]
    if (check_bill(r["executed"])!=max(caps) or set(r["scores"])!=set(CAPS)
            or set(r["curve"])!=set(map(str,caps)) or caps!=sorted(caps)):
        raise ValueError("Invalid cutoffs")
    prev = steps = 0
    for b,cap in zip(CAPS,caps):
        point = r["curve"][str(cap)]
        used = check_bill(point["paid"])
        scores = r["scores"][b]
        if not (prev<=used<=cap and steps<=point["updates"]<=len(r["order"]) and
                np.shape(point["weights"])==ref.w.shape and set(scores)=={"initial","final"} and
                all(np.shape(v)==(2,) for v in scores.values())):
            raise ValueError("Invalid snapshot")
        prev,steps = used,point["updates"]
    if steps!=len(r["order"]):
        raise ValueError("History length mismatch")
    io.canonical(r)


def run_one(args):
    folder,sig,j = args
    result,perf = evaluate(j)
    validate(j,result)
    body = dict(signature=sig,job=j,result=result)
    file = folder/(parent.name(j)+".json")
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
    receipt = io.read(folder/(parent.name(j)+".json"))
    body = receipt["body"]
    if (body["signature"]!=sig or body["job"]!=j or
            io.digest(io.canonical(body))!=receipt["sha256"]):
        raise ValueError("Receipt mismatch "+parent.name(j))
    validate(j,body["result"])
    return body["result"]


def collect(folder,sig,work,stage,verify=False):
    todo,stats = [],[]
    start = time.perf_counter()
    if not verify:
        with progress("检查可恢复轨迹",len(work)) as tick:
            for j in work:
                if (folder/(parent.name(j)+".json")).exists():
                    read_one(folder,sig,j)
                else:
                    todo.append((folder,sig,j))
                tick(1)
        if todo:
            with progress(stage,len(work),len(work)-len(todo)) as tick:
                with mp.get_context("spawn").Pool(min(len(todo),SPEC["workers"])) as pool:
                    it = pool.imap_unordered(run_one,todo)
                    while len(stats)<len(todo):
                        try:
                            stats.append(it.next(timeout=.55))
                            tick(1)
                        except mp.TimeoutError:
                            tick()
    results = {}
    with progress("复核轨迹与资源",len(work)) as tick:
        for j in work:
            results[parent.name(j)] = read_one(folder,sig,j)
            tick(1)
    return results,stats,time.perf_counter()-start


def rank_check(model,rng):
    """Witness for tagged-unitary rank; no claim about unlabeled distributions."""
    z = rng.random((14,3))
    n = model.n
    a = model.forward(z)[0]
    u = circuits(a,n)
    ref = np.roll(u,1,axis=0)
    probes = rng.normal(size=(4**n,12))+1j*rng.normal(size=(4**n,12))
    change = np.zeros(len(z))
    v = rng.normal(size=model.w.shape)
    tangent = []
    for pos in range(model.positions):
        jac = model.forward(z,pos)[1]
        delta = np.zeros(model.positions)
        delta[pos] = np.pi/2
        hi,lo = [circuits(a+s*delta,n) for s in (1,-1)]
        change += (bell_success(hi,ref,False)-bell_success(lo,ref,False))*(jac@v[:,pos])/2
        du = (hi-lo)/np.sqrt(8.)
        du -= u*(np.einsum("bij,bij->b",u.conj(),du)/2**n)[:,None,None]
        probe = (du.reshape(len(z),-1)@probes).real
        tangent.extend([(probe*coef[:,None]).ravel() for coef in jac.T])
    initial = model.w.copy()
    def prob(sign):
        model.w[:] = initial+sign*1e-5*v
        return bell_success(circuits(model.forward(z)[0],n),ref,False)
    discrepancy = float(np.max(abs(change-(prob(1)-prob(-1))/2e-5)))
    model.w[:] = initial
    sv = np.linalg.svd(tangent,compute_uv=False)
    return dict(rank=int(sum(sv>sv[0]*1e-9)),params=model.w.size,error=discrepancy)


def check(pairs):
    stats,charges = {},0
    np.testing.assert_allclose(DIRECTIONS.T@DIRECTIONS,4*np.eye(3)/3,atol=1e-15)
    s = np.linspace(0.,3.,1001)
    cdf = sum(c*np.maximum(s-j,0)**3 for j,c in enumerate([1,-3,3,-1]))/6
    np.testing.assert_allclose(uniformize(2*s-3),np.sqrt(3)*(2*cdf-1),atol=2e-14)
    with progress("复现 H、物理初值、方向导数与切点",len(CELLS)) as tick:
        for i,(_,n) in enumerate(CELLS):
            seed = [SPEC["check_seed"],i,0,0]
            teacher = teacher_for(*seed[:3])
            cfg = next(j["config"] for j in pairs if j["seed"][1]==i)
            ref = parent.fit(teacher,seed,cfg,"H",[2048,4096])
            ref.pop("prefixes")
            if ref!=fit(teacher,seed,cfg,"H",[2048,4096]):
                raise ValueError("H trainer mismatch")
            charges += 8192
            rng = rng_for(*seed,99)
            z = rng.random((24,3))
            for arm in ARMS:
                model = Projection(n,seed,arm)
                if arm in ("T","I"):
                    reference = Control(n,seed,"S" if arm=="T" else "H")
                    np.testing.assert_allclose(model.forward(z)[0],reference.forward(z)[0],atol=1e-14)
                else:
                    x = 2*z-1
                    values = []
                    for l in range(2):
                        for k in range(3):
                            for site in range(n-int(k==2)):
                                j = (site+k+2*l)%4
                                values.append(x@np.array([(1,1,1),(1,-1,-1),(-1,1,-1),(-1,-1,1)][j]))
                    u = np.array(values).T
                    want = model.w[0]+model.w[1]*(u if arm=="P" else uniformize(u))
                    np.testing.assert_allclose(model.forward(z)[0],want,atol=1e-14)
                if (n,arm) not in stats:
                    stats[n,arm] = rank_check(model,rng)
                both = fit(teacher,seed,cfg,arm,[2048,4096])
                single = fit(teacher,seed,cfg,arm,[2048])
                if both["curve"]["2048"]!=single["curve"]["2048"]:
                    raise ValueError("Cutoff changed training")
                charges += 6144
            tick(1)
    if (charges>327680 or any(v["rank"]!=v["params"] or v["error"]>1e-6 for v in stats.values())):
        raise ValueError((charges,stats))
    print("自检通过",charges,"读数，最大方向导数差",max(v["error"] for v in stats.values()))
    print("P 和 U 的局部秩",[(n,stats[n,"P"]["rank"],stats[n,"U"]["rank"]) for n in (1,2,3,4,6)])


def report(folder,pairs,results,archived,sig,verify):
    with progress("核验配对结果与报告",2) as tick:
        data = summarize(pairs,results,archived,SPEC,sig)
        text = markdown(data)
        tick(1)
        if not verify:
            io.publish(folder/"comparison.json",data)
            parent.publish_text(folder/"comparison.md",text)
        if (io.read(folder/"comparison.json")!=data or
                (folder/"comparison.md").read_text(encoding="utf8")!=text):
            raise ValueError("Summary changed")
        tick(1)
    return data


def dry_report(folder,pairs,archived,sig):
    # Fixture only. No formal fits, predictions, or output in the formal directory.
    rows = {}
    for j in jobs(pairs):
        a,key = j["arm"],j["key"]
        curve,scores = {},{}
        for b,p in j["points"].items():
            old = archived["budgets"][b]["teachers"][key]
            limit = p["limit"]
            initial = old["initS" if a=="T" else "initH"]
            scores[b] = dict(initial=[initial]*2,final=[old["H"]]*2)
            curve[str(limit)] = dict(updates=1,paid=dict(inverse=limit))
        bill = dict(teacher=limit,student=0,inverse=limit,handles=[1,1],max_replay=1,
                    teacher_cx=None,student_cx=0,bell_cx=0,rejected=0,encoding_gates=0)
        rows[parent.name(j)] = dict(curve=curve,scores=scores,executed=bill)
    data = report(folder,pairs,rows,archived,sig,False)
    report(folder,pairs,rows,archived,sig,True)
    blocks = data["budgets"]
    if data["decision"]["verdict"]!="保留 H，P 未决":
        raise ValueError("Inconsistent decision on ties")
    for v in blocks.values():
        for group in [v["suite"],*v["families"].values()]:
            group["P-A"]["mean"] = 0.
            group["P-H"]["mean"] = -.011
    if decision(blocks,SPEC)["verdict"]!="P 进入独立复核候选":
        raise ValueError("Advancement rule failed")
    blocks[CAPS[-1]]["suite"]["P-H"]["mean"] = .011
    if decision(blocks,SPEC)["verdict"]!="搁置这套固定投影":
        raise ValueError("Stop rule failed")


def projection(pairs,work,stats,elapsed,setup):
    def schedule(times):
        loads = [0.]*SPEC["workers"]
        for t in times:
            loads[loads.index(min(loads))] += t
        return max(loads)
    samples = {(p["cell"],p["arm"],p["reads"]):p for p in stats}
    def sample(j,k):
        return samples[j["seed"][1],j["arm"],k]
    raw = [sample(j,j["points"][CAPS[-1]]["limit"]) for j in work]
    fixed = max(0.,elapsed-schedule([s["train"]+s["score"] for s in raw]))
    estimates = []
    size = 0
    for k in SPEC["bench_caps"]:
        times = []
        for j in jobs(pairs):
            s = sample(j,k)
            limit = j["points"][CAPS[-1]]["limit"]
            times.append(s["train"]*limit/k+s["score"])
            if k==max(SPEC["bench_caps"]):
                size += s["bytes"]+int(10*limit/650)
        estimates.append(round(setup+fixed+schedule(times),2))
    return dict(wall_seconds=estimates,setup_seconds=round(setup,3),fixed_seconds=round(fixed,3),
                bench_elapsed=round(elapsed,3),train_reads=sum(s["reads"] for s in stats),
                formal_reads=SPEC["reads"],largest_worker_bytes=max(s["peak"] or 0 for s in stats),
                estimated_receipt_bytes=size)


def benchmark(pairs,archived,sig,setup):
    work = []
    for c in sorted(range(len(CELLS)),key=lambda i:-CELLS[i][1]):
        cfg = next(j["config"] for j in pairs if j["seed"][1]==c)
        for a in ARMS:
            for idx,cap in enumerate(SPEC["bench_caps"]):
                points = {b:dict(limit=v) for b,v in zip(CAPS,[cap//2,cap])}
                work.append(dict(seed=[SPEC["bench_seed"],c,idx,0],key=f"bench-{c}-{idx}",
                                 points=points,config=cfg,arm=a))
    BASE.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=BASE) as tmp:
        folder = Path(tmp)
        dry_report(folder,pairs,archived,sig)
        results,stats,elapsed = collect(folder,sig,work,"协议外短测与评分")
        resumed,extra,_ = collect(folder,sig,work,"恢复测试")
        if resumed!=results or extra or len(stats)!=80:
            raise ValueError("Recovery failed")
        read,_,_ = collect(folder,sig,work,"只读测试",True)
        if read!=results:
            raise ValueError("Verification failed")
    plan = projection(pairs,work,stats,elapsed,setup)
    if plan["train_reads"]!=1638400:
        raise ValueError("Incorrect timing bill")
    target = BASE/"timing"/(sig[:16]+f"-{time.time_ns()}.json")
    target.parent.mkdir(exist_ok=True)
    io.publish(target,dict(signature=sig,projection=plan,samples=stats))
    print(plan,target)


def main():
    start = time.perf_counter()
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=["check","bench","run","verify"])
    action = cli.parse_args().action
    pairs,archived,meta = inputs()
    sig = io.digest(io.canonical(meta))
    print(SPEC["card"],sig,flush=True)
    if action=="check":
        check(pairs)
        return
    if action=="bench":
        benchmark(pairs,archived,sig,time.perf_counter()-start)
        return
    folder = BASE/sig[:16]
    verify = action=="verify"
    if not verify:
        folder.mkdir(parents=True,exist_ok=True)
        io.publish(folder/"manifest.json",meta)
    if io.read(folder/"manifest.json")!=meta:
        raise ValueError("Source mismatch")
    results,_,_ = collect(folder,sig,jobs(pairs),"训练与两档评分",verify)
    data = report(folder,pairs,results,archived,sig,verify)
    print("完成",f"{time.perf_counter()-start:.1f}s",data["decision"]["verdict"],folder/"comparison.md")


if __name__=="__main__":
    main()
