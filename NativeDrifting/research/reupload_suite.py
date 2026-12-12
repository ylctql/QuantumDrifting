"""NATIVE-019. Run from any directory. Archived A models are never trained here."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import multiprocessing as mp
from pathlib import Path
import sys
import time

import shared_comparison as old  # pins BLAS threads before numpy
import numpy as np
from scipy.stats import t
from shared_circuits import CELLS, Student, rng_for
from shared_scoring import teacher_for
from shared_training import bell_success
from graph_reupload import GraphReupload, train
from reupload import energy

io = old.io
SPEC = io.read(io.ROOT/"research/protocols/NATIVE-019.json")
CAPS = SPEC["caps"]
LABELS = ["固定 Ising","固定 Ising","相关 Pauli","相关 Pauli","连续相位",
          "连续 Ising","连续 Ising","XX/ZZ 混合","随机场 Heisenberg","随机场 Heisenberg"]


@contextmanager
def progress(stage,total):
    start = time.monotonic()
    done = resumed = 0
    last = start-60
    tty = sys.stderr.isatty()
    def tick(count=0,cache=False,status=""):
        nonlocal last,done,resumed
        done += count
        if cache:
            resumed += count
        now = time.monotonic()
        if not status and now-last < (.6 if tty else 30):
            return
        last = now
        elapsed = now-start
        line = f"{stage}  {done}/{total}  {elapsed:.1f}s  {status}"
        if not status and done>resumed and done<total and stage.startswith("训练"):
            line += f"  ETA ~{elapsed*(total-done)/(done-resumed):.0f}s"
        print(("\r"+line.ljust(88)) if tty else line, file=sys.stderr,
              end="\n" if status or not tty else "",flush=True)
    tick()
    try:
        yield tick
        if done != total:
            raise ValueError("Incomplete "+stage)
    except BaseException:
        tick(status="中断或失败")
        raise
    tick(status="完成")


def inputs():
    src = io.ROOT/"runs/NATIVE-014"/SPEC["ancestor"][:16]
    cfg,lock = io.read(io.ROOT/old.SPEC),io.read(src/"configuration-lock.json")
    if (old.manifest()!=io.read(src/"manifest.json")
        or io.digest(io.canonical(old.manifest()))!=SPEC["ancestor"]
        or io.digest(io.canonical(lock))!=SPEC["lock_digest"] or cfg["seeds"]["variance"]!=SPEC["seed"]):
        raise ValueError("NATIVE-014 source, seed or lock mismatch")
    sig = io.digest(io.canonical([SPEC["ancestor"],lock]))
    jobs,refs = {},{}
    with progress("核验方案 A 存档",2*len(CELLS)*SPEC["teachers"]) as tick:
        for j in old.build_jobs(cfg,"variance",SPEC["teachers"],1,lock):
            if (j.arch,j.rule)!=("shared","qdm"):
                continue
            rec = old.read_receipt(src/"variance"/(j.key+".json"),sig,j)
            if rec["config"]!=list(j.config) or j.config[1]:
                raise ValueError("Unexpected setting")
            key = f"c{j.cell}-t{j.instance:03}"
            job = jobs.setdefault(key,dict(key=key,seed=[j.base,j.cell,j.instance,j.replica],
                                           old={str(c):{} for c in CAPS},refs={}))
            refs[j.key] = job["refs"][j.key] = io.digest(io.canonical(rec))
            if j.k==4:
                job["config"] = list(j.config)
            for cap in CAPS:
                point = [p for p in rec["curve"] if p["paid"]["inverse"]<=cap][-1]
                job["old"][str(cap)][str(j.k)] = {k:point[k] for k in ("paid","weights","budget")}
            tick(1)
    if any(set(value)!={"4","8"} for j in jobs.values() for value in j["old"].values()):
        raise ValueError("Incomplete pairs")
    manifest = dict(card="NATIVE-019",split="dev",parent=SPEC["ancestor"],lock=SPEC["lock_digest"],
                    receipts=refs,files={f:io.digest((io.ROOT/f).read_bytes()) for f in SPEC["inputs"]})
    # Start large tasks first, but interleave them with small tasks.
    return sorted(jobs.values(),key=lambda j:(-CELLS[j["seed"][1]][1],j["key"])),manifest


def explicit(m,x):
    d = 2**m.n
    u = np.eye(d,dtype=complex)
    for op,i,v in m.gates(x):
        if op=="cx":
            indices = np.arange(d)
            u = u[indices^(((indices>>(m.n-i-1))&1)<<(m.n-v-1))]
        else:
            a,b = np.cos(v/2),np.sin(v/2)
            gate = {"ry":[[a,-b],[b,a]],"rx":[[a,-1j*b],[-1j*b,a]],
                    "rz":np.diag([a-1j*b,a+1j*b])}[op]
            u = np.kron(np.kron(np.eye(2**i),gate),np.eye(2**(m.n-i-1))) @ u
    return u


def diagnostics(n,**kwargs):
    rng = rng_for(SPEC["check_seed"],n)
    m = GraphReupload(n,rng=rng,**kwargs)
    x = m.latent(rng,14)
    a = m.angles(x)
    u = m.unitary(a)
    ref = np.roll(u,1,axis=0)
    err = max(np.max(abs(explicit(m,x[0])-u[0])),np.max(abs(u.conj().transpose(0,2,1)@u-np.eye(2**n))))
    assert sum(op=="cx" for op,*_ in m.gates(x[0]))==m.cx
    assert np.array_equal(u,m.unitary(m.angles(x)))
    initial = m.theta.copy()
    v = rng.normal(size=m.count)
    change = np.zeros(len(x))
    # Independent random linear probes of the phase-free tangent at each input.
    probes = rng.normal(size=(16,4**n))+1j*rng.normal(size=(16,4**n))
    tangent = []
    internal = []
    for pos in range(m.positions):
        cols,jac,(hi,lo) = m.shifts(x,a,pos)
        diff = (bell_success(hi,ref,False)-bell_success(lo,ref,False))/2
        change += diff*(jac@v[cols])
        du = (hi-lo)/np.sqrt(8)
        du -= u*(np.einsum("bij,bij->b",u.conj(),du)/2**n)[:,None,None]
        probe = (du.reshape(len(x),-1)@probes.T).real
        for weight in jac.T:
            tangent.append((probe*weight[:,None]).ravel())
            # Evaluate derivatives of all fixed-latent pair fidelities.
            ut = u.reshape(len(x),-1)
            dt = du.reshape(len(x),-1)*weight[:,None]
            relative = dt@ut.conj().T
            internal.append((2*((relative+relative.conj().T)*(ut@ut.conj().T).conj()).real/4**n).ravel())
    def prob(sign):
        m.theta[:] = initial+sign*1e-5*v
        return bell_success(m.unitary(m.angles(x)),ref,False)
    grad = float(np.max(abs(change-(prob(1)-prob(-1))/2e-5)))
    if err>1e-11 or grad>1e-6:
        raise ValueError("Gate or gradient check failed")
    def rank(rows):
        sv = np.linalg.svd(rows,compute_uv=False)
        return int(sum(sv>sv[0]*1e-9))
    return dict(n=n,layers=m.layers,params=m.count,sites=m.positions,cx=m.cx,
                tangent=rank(tangent),pair_rank=rank(internal),gate_error=float(err),grad_error=grad)


def check(jobs):
    reports,timings = [],{}
    counts = 0
    with progress("门表、参数导数与预算切点",17) as tick:
        for n in (1,2,3,4,6):
            reports.append(diagnostics(n))
            tick(1)
        reports.append(diagnostics(3,edges=[(2,0),(1,2),(0,1)],layers=3,dim=4))
        tick(1)
        for c in range(len(CELLS)):
            seed = [SPEC["check_seed"],c,0,0]
            cfg = next(j["config"] for j in jobs if j["seed"][1]==c)
            teacher = teacher_for(*seed[:3])
            start = time.monotonic()
            first = train(teacher,seed,cfg,[2048,4096])
            timings[c] = time.monotonic()-start
            second = train(teacher,seed,cfg,[4096])
            if (first["curve"]["4096"]!=second["curve"]["4096"] or
                    first["executed"]!=second["executed"] or first["executed"]["inverse"]!=4096):
                raise ValueError("Cutoff changes continuation")
            counts += 8192
            tick(1)
        seed = [SPEC["check_seed"],9,1,0]
        start = time.monotonic()
        extra = train(teacher_for(*seed[:3]),seed,next(j["config"] for j in jobs if j["seed"][1]==9),[16384])
        timings[9] = (time.monotonic()-start)/4
        counts += extra["executed"]["inverse"]
        tick(1)
    print("结构自检",reports)
    print("自检读数",counts,"每格 4096 次的秒数",timings)
    print("训练秒数粗估（不含评分、进程启动及争用）",round(max(max(timings.values()),sum(timings.values())*4/6)*64,2))


def cuts(job):
    return sorted(set(CAPS+[v["paid"]["inverse"] for cap in job["old"].values() for v in cap.values()]))


def evaluate(job):
    seed = job["seed"]
    n = CELLS[seed[1]][1]
    run = train(teacher_for(*seed[:3]),seed,job["config"],cuts(job))
    scores = {}
    for cap in CAPS:
        key = str(cap)
        cache = {}
        def measure(m):
            return energy(seed,cap+SPEC["score_offset"],SPEC["panel"],m)
        def ours(bound):
            theta = run["curve"][str(bound)]["theta"]
            if tuple(theta) not in cache:
                cache[tuple(theta)] = measure(GraphReupload(n,theta=theta))
            return cache[tuple(theta)]
        s = {"full":ours(cap)}
        if cap==CAPS[-1]:
            s["initial"] = measure(GraphReupload(n,theta=run["initial"]))
        for k,p in job["old"][key].items():
            m = Student("shared",np.asarray(p["weights"]),n)
            m.weights = np.asarray(p["weights"])  # archived W is already in feature coordinates
            s["A"+k] = measure(m)
            s["matched"+k] = ours(p["paid"]["inverse"])
        scores[key] = s
    old_bills = {cap:{k:item["paid"] for k,item in row.items()} for cap,row in job["old"].items()}
    return dict(key=job["key"],seed=seed,config=job["config"],refs=job["refs"],
                archived=old_bills,scores=scores,**run)


def validate(job,r):
    family,n = CELLS[job["seed"][1]]
    if any(r[k]!=job[k] for k in ("key","seed","config","refs")) or sorted(map(int,r["curve"]))!=cuts(job):
        raise ValueError("Bad pairing")
    if r["executed"]["inverse"]!=CAPS[-1] or len(r["initial"])!=14*n-4:
        raise ValueError("Invalid cutoff or initialization")
    t = {"bank":16*(n-1),"control":16*(n-1),"phase":0,"pauli":0,"mixed":2,"exchange":None}[family]
    last = steps = 0
    for cut in cuts(job)+[None]:
        if cut is not None:
            point = r["curve"][str(cut)]
            b = point["paid"]
            if steps>point["updates"] or len(point["theta"])!=14*n-4:
                raise ValueError("Invalid snapshot")
            steps = point["updates"]
        else:
            b = r["executed"]
            cut = CAPS[-1]
        p,q,inv = b["teacher"],b["student"],b["inverse"]
        if not (min(p,q)>=0 and last<=inv<=cut and inv==p+q and 0<=b["max_replay"]<=128
                and b["teacher_cx"]==(None if t is None else t*p) and b["bell_cx"]==2*n*inv
                and b["student_cx"]==4*(n-1)*(q+inv) and b["encoding_gates"]==(8*n-2)*(q+inv)):
            raise ValueError("Inconsistent training bill")
        last = inv
    for cap in CAPS:
        actual = r["scores"][str(cap)]
        need = {"A4","A8","matched4","matched8","full"}
        if cap==CAPS[-1]:
            need.add("initial")
        if (set(actual)!=need or any(len(v)!=2 for v in actual.values())
            or r["archived"][str(cap)]!={k:x["paid"] for k,x in job["old"][str(cap)].items()}):
            raise ValueError("Invalid score or archive reference")
    io.canonical(r)


def execute(args):
    folder,sig,job = args
    result = evaluate(job)
    validate(job,result)
    body = dict(signature=sig,result=result)
    io.publish(folder/(job["key"]+".json"),dict(body=body,sha256=io.digest(io.canonical(body))))
    return job["key"]


def read_one(folder,sig,job):
    rec = io.read(folder/(job["key"]+".json"))
    if rec["body"]["signature"]!=sig or rec["sha256"]!=io.digest(io.canonical(rec["body"])):
        raise ValueError("Bad receipt "+job["key"])
    result = rec["body"]["result"]
    validate(job,result)
    return result


def pair_stat(cells):
    # Independent teacher blocks within a size cell. Family and suite weights
    # are applied to cell means, never to shots, restarts or individual panels.
    families = sorted(set(CELLS[c][0] for c in cells))
    w = {c:1/len(families)/sum(CELLS[j][0]==CELLS[c][0] for j in cells) for c in cells}
    means = {k:float(sum(w[c]*a[k].mean() for c,a in cells.items()))
             for k in next(iter(cells.values()))}
    def contrast(keys):
        ds = {c:sum(weight*r[name] for name,weight in keys.items()) for c,r in cells.items()}
        mean = float(sum(w[c]*v.mean() for c,v in ds.items()))
        se = np.sqrt(sum(w[c]**2*v.var(ddof=1)/len(v) for c,v in ds.items()))
        half = float(t.ppf(.975,SPEC["teachers"]-1)*se)
        return dict(mean=mean,ci=[mean-half,mean+half],wins=int(sum((d<0).sum() for d in ds.values())),
                    count=sum(map(len,ds.values())))
    return dict(means=means,matched4=contrast({"matched4":1,"A4":-1}),
                matched8=contrast({"matched8":1,"A8":-1}),full4=contrast({"full":1,"A4":-1}),
                full8=contrast({"full":1,"A8":-1}),mixed=contrast({"full":1,"A4":-.5,"A8":-.5}))


def summarize(rows,sig):
    groups = defaultdict(list)
    for r in rows:
        groups[r["seed"][1]].append(r)
    if set(groups)!=set(range(len(CELLS))) or any(sorted(x["seed"][2] for x in group)!=list(range(SPEC["teachers"])) for group in groups.values()):
        raise ValueError("Incomplete suite")
    budgets = {}
    for cap in map(str,CAPS):
        cells = {}
        for c,block in groups.items():
            a = {k:np.array([np.mean(r["scores"][cap][k]) for r in block]) for k in block[0]["scores"][cap]}
            for k in ("4","8"):
                used = [r["archived"][cap][k]["inverse"] for r in block]
                a["paidA"+k] = np.array(used)
                a["paidMatched"+k] = np.array([r["curve"][str(x)]["paid"]["inverse"] for r,x in zip(block,used)])
            a["paidFull"] = np.array([r["curve"][cap]["paid"]["inverse"] for r in block])
            cells[c] = a
        families = {name:pair_stat({c:x for c,x in cells.items() if CELLS[c][0]==name})
                    for name in sorted({v[0] for v in CELLS})}
        budgets[cap] = dict(cells={str(c):pair_stat({c:a}) for c,a in cells.items()},
                            families=families,suite=pair_stat(cells))
    hi = budgets[str(CAPS[-1])]
    delta = hi["suite"]["matched4"]["mean"]
    grouped = [x["matched4"]["mean"] for x in hi["families"].values()]
    margin,tail = SPEC["margin"],SPEC["tail_margin"]
    decision = ("expand" if delta<=margin and sum(x<=margin for x in grouped)>=4 and max(grouped)<=tail
                else "hold" if delta>margin or sum(x>tail for x in grouped)>=2 else "undecided")
    bills = [r["executed"] for r in rows]
    cost = {k:sum(b[k] for b in bills) for k in ("teacher","student","inverse","student_cx","bell_cx","encoding_gates","rejected")}
    cost.update(handles=np.sum([b["handles"] for b in bills],axis=0).tolist(),
                known_teacher_cx=sum(b["teacher_cx"] or 0 for b in bills),
                unknown_cx_teacher_calls=sum(b["teacher"] for b in bills if b["teacher_cx"] is None),
                max_replay=max(b["max_replay"] for b in bills),
                unused_tail=sum(r["executed"]["inverse"]-r["curve"][str(CAPS[-1])]["paid"]["inverse"] for r in rows))
    return dict(signature=sig,split="dev",decision=decision,budgets=budgets,cost=cost)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["check","run","verify"])
    args = parser.parse_args()
    start = time.monotonic()
    jobs,manifest = inputs()
    if args.action=="check":
        check(jobs)
        return
    sig = io.digest(io.canonical(manifest))
    folder = io.ROOT/"runs"/"NATIVE-019"/sig[:16]
    if args.action=="run":
        folder.mkdir(parents=True,exist_ok=True)
        io.publish(folder/"manifest.json",manifest)
    if io.read(folder/"manifest.json")!=manifest:
        raise ValueError("Inconsistent suite manifest")
    todo = []
    with progress("训练与重评分" if args.action=="run" else "收据核验",len(jobs)) as tick:
        for job in jobs:
            if (folder/(job["key"]+".json")).exists() or args.action=="verify":
                read_one(folder,sig,job)
                tick(1,cache=True)
            else:
                todo.append((folder,sig,job))
        if todo:
            with mp.get_context("spawn").Pool(min(len(todo),SPEC["workers"])) as pool:
                it = pool.imap_unordered(execute,todo)
                for _ in todo:
                    while True:
                        try:
                            it.next(timeout=.6)
                            tick(1)
                            break
                        except mp.TimeoutError:
                            tick()
    with progress("汇总配对",len(jobs)) as tick:
        rows = []
        for job in jobs:
            rows.append(read_one(folder,sig,job))
            tick(1)
        result = summarize(rows,sig)
        if args.action=="run":
            io.publish(folder/"comparison.json",result)
        if io.read(folder/"comparison.json")!=result:
            raise ValueError("Inconsistent summary")
    print(folder, result["decision"], f"{time.monotonic()-start:.1f}s")
    for cap,b in result["budgets"].items():
        print(cap,b["suite"]["matched4"],b["suite"]["means"])


if __name__=="__main__":
    main()
