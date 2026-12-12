"""NATIVE-018 worker. A finite readout arm and a separate exact-matrix diagnostic."""
import multiprocessing as mp
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import c2_pilot as p
import numpy as np
from scipy.stats import wasserstein_distance
from c2_slope import (SlopedC2, K, encode, forward, hw, invariant, objective,
                          oracle, predicted, train)
from shared_scoring import target_panel
from shared_training import bell_success

io = p.io
WIDTH = float(np.sin(K)**2)


def checks(s, c):
    rng = p.rng_for(s["diagnostic_seed"],c,333)
    t = rng.normal(0, .7, 13)
    u = rng.uniform(-1,1,(32,2))
    u[:4] = [[0,0],[1,0],[1,1],[-1,1]]
    x = encode(u)
    ref = p.C2(2,"full",t[:12],K)
    base = ref.evaluate(ref.encode(u),t[:12])
    err = [np.max(abs(base-forward(x,np.r_[t[:12],0.]))),np.max(abs(predicted(u,t[:12])-invariant(base)))]
    test = forward(x,t)
    err.append(np.max(abs(predicted(u,t)-invariant(test))))
    for mode in ("direct","compact"):
        m = SlopedC2(t,mode=mode)
        compiled = hw._unitary(2,len(u),m._gates(u,t))
        err.append(np.max(abs(test-compiled)))
        for pos in range(len(m.groups)):
            _, _, shifts = m.shifted(x,pos)
            for sign,expected in zip((1,-1),shifts):
                bind = iter(m.bindings(u,position=pos,sign=sign).T)
                gates = [(g,i,v if g=="cx" else next(bind)) for g,i,v in m._gates(u,t)]
                err.append(np.max(abs(expected-hw._unitary(2,len(u),gates))))
    f = objective(p.teacher_for(s["diagnostic_seed"],c,333),s["student_order"],s["teacher_order"],s["smooth"])
    grad_err = []
    for v in (t[:12],t):
        g = f(v)[1]
        fd = [(f(v+e)[0]-f(v-e)[0])/2e-5 for e in np.eye(len(v))*1e-5]
        grad_err.append(np.max(abs(g-fd)))
    def prob(v):
        return bell_success(forward(x,v),base,False)
    for pos in range(len(m.groups)):
        cols,jac,(hi,lo) = m.shifted(x,pos)
        g = .5*(bell_success(hi,base,False)-bell_success(lo,base,False))
        for i, j in enumerate(cols):
            step = np.eye(13)[j]*1e-5
            grad_err.append(np.max(abs((prob(t+step)-prob(t-step))/2e-5-g*jac[:,i])))
    if max(err)>1e-11 or max(grad_err)>1e-6:
        raise ValueError("Compiled unitary, invariant or gradients disagree")
    return float(max(err)),float(max(grad_err))


def characterize(v):
    v = np.sort(v)
    counts = np.searchsorted(v,v+WIDTH+1e-12,side="right") - np.arange(len(v))
    return dict(span=float(np.ptp(v)),omitted=float(1-counts.max()/len(v)),
                quantiles=np.quantile(v,[0,.05,.25,.5,.75,.95,1]).tolist())


def worker(args):
    s, cell, i, old = args
    base = s["seed"]
    lo, hi = s["caps"]
    teacher = p.teacher_for(base,cell,i)
    seeds = [(base,cell,i,r) for r in (0,1)]
    finite = [train(teacher,seed,row["initial"],s["caps"]) for seed,row in zip(seeds,old)]
    for r,run in enumerate(finite):
        for budget in s["caps"]:
            item = run["curve"][str(budget)]
            if not 0 < item["paid"]["inverse"] <= budget:
                raise ValueError("Missing cutoff")
            model = SlopedC2(item["theta"])
            item["energy"] = p.energy(seeds[r],budget,p.prior.PANEL,model)
    original = [np.array(row["curve"][str(hi)]["theta"]) for row in old]
    extra = [np.array(run["curve"][str(hi)]["theta"]) for run in finite]
    rng = p.rng_for(s["diagnostic_seed"],cell,i,7)
    common = [rng.uniform(-np.pi,np.pi,12) for _ in range(2)]
    for theta in common:
        theta[[7,9]] *= .35
    fits = {
        "base":oracle(teacher,original+common,s),
        "extra":oracle(teacher,extra+[np.r_[v,g] for v,g in zip(common,(.7,-.7))],s)}
    matrices = teacher.bank if teacher.bank is not None else np.concatenate(
        [target_panel(base,cell,i,hi,panel,p.prior.PANEL)[0] for panel in (0,1)])
    target = invariant(matrices)
    stats = {"teacher":characterize(target)}
    for arm, fit in fits.items():
        theta = fit["theta"]
        model = SlopedC2(theta) if arm=="extra" else p.C2(2,"full",theta,K)
        fit["energy"] = [p.energy(seed,hi,p.prior.PANEL,model) for seed in seeds]
    z = rng.uniform(-1,1,(4096,2))
    actions = dict(base=original,extra=extra,white_base=[np.array(fits["base"]["theta"])],
                   white_extra=[np.array(fits["extra"]["theta"])])
    for arm, params in actions.items():
        stats[arm] = []
        for t in params:
            values = predicted(z,t)
            if len(t)==12 and np.ptp(values) > WIDTH+1e-12:
                raise ValueError("Width bound violated")
            stats[arm].append(dict(**characterize(values),w1=float(wasserstein_distance(target,values))))
    scores = {}
    for b in (str(lo),str(hi)):
        scores[b] = {
            "A":float(np.mean([row["scores"][b][k] for row in old for k in ("A4","A8")])),
            "base":float(np.mean([row["scores"][b]["C"] for row in old])),
            "extra":float(np.mean([v["curve"][b]["energy"] for v in finite]))}
    scores[str(hi)].update({f"white_{k}":float(np.mean(v["energy"])) for k,v in fits.items()})
    return dict(instance=i,cell=cell,stats=stats,scores=scores,finite=finite,fits=fits,
                archived_sha=[row["sha256"] for row in old])


def main(settings,cell):
    c = cell["family"]
    err, ge = checks(settings,c)
    jobs, previous, meta = p.inputs()
    sig = io.digest(io.canonical(meta))
    root = p.BASE/sig[:16]
    if sig != settings["parent"] or io.read(root/"manifest.json")!=meta or K != p.KAPPA:
        raise ValueError("Archive mismatch")
    tasks = []
    for i in range(cell["start"],cell["start"]+4):
        old = []
        for j in jobs:
            if j["variant"]=="full" and j["seed"][1:3]==[c,i]:
                row = p.read_job(root,sig,j)
                if row["seed"]!=[settings["seed"],c,i,len(old)]:
                    raise ValueError("Teacher pairing mismatch")
                row["sha256"] = io.digest(io.canonical(row))
                for b in settings["caps"]:
                    cap = str(b)
                    a = previous[j["key"].removesuffix("-full")]["scores"][cap]
                    row["scores"][cap] = {"A4":a["A4"],"A8":a["A8"],"C":row["scores"][cap][cap]}
                old.append(row)
        if len(old)!=2:
            raise ValueError("Teacher block incomplete")
        tasks.append((settings,c,i,old))
    with mp.get_context("spawn").Pool(settings["workers"]) as pool:
        data = pool.map(worker,tasks)
    runs = [run for v in data for run in v["finite"]]
    return dict(metrics=dict(teachers=len(data),trajectories=len(runs),
                reads=sum(run["executed"]["inverse"] for run in runs),
                max_identity_error=err,max_gradient_error=ge),results=data,width=WIDTH)


if __name__ == "__main__":
    import json
    request=json.load(sys.stdin)
    print(json.dumps(main(**request),allow_nan=False))
