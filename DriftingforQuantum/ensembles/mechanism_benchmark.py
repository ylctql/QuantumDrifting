"""Run the archive audit, matched factorial, and locked independent replication."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict
import hashlib
import os
import time

for var in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[var]="1"

import numpy as np
import torch
from filelock import FileLock
from threadpoolctl import threadpool_limits
from benchmark import save,measure_peak
from mechanism_analysis import FEATS,archive_tables,forecast,freeze,load,retrospective,summarize
from trajectory_mechanism import (ARMS,assessment_conditions,measured,predictions_input,
                                 propagate,references,simple_controls,targets,train)
from unravel_benchmark import FILES,KEY as ARCHIVE_KEY,ROOT,SEEDS as ARCHIVE_SEEDS
from unravel_console import Progress
from unravel_fit import HistoryBank,rng
from unravel_source import (BUDGETS,DEPTHS,FAMILIES,SIZES,conditions,entropy,sanity,trajectories,
                           product_kets,codes,estimate_states,readout)

ARCHIVE=ROOT/"results"/"unravel-full-fc28335802"
NEW_SEEDS=tuple(range(28101,28109))
RATES=(.001,.003)
STEPS=(256,512)
SOURCE_FILES=(*FILES,"trajectory_mechanism.py","mechanism_analysis.py","mechanism_benchmark.py")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_once(path,content):
    if path.exists():
        if load(path)!=content:
            raise ValueError(f"Saved design or inputs changed: {path}")
    else:
        save(path,content)


def cell_name(n,f,s):
    return f"{n}q-{f}-{s}"


def cells(quick):
    if quick:
        old=[(n,FAMILIES[i%3],ARCHIVE_SEEDS[0]) for i,n in enumerate(SIZES)]
        fresh=[(n,("ising","xxz","brick","xy")[i],28007) for i,n in enumerate(SIZES)]
        return dict(audit=old,dev=old,blind=fresh,confirm=fresh)
    old=[(n,f,s) for s in ARCHIVE_SEEDS for n in SIZES for f in FAMILIES]
    new=[(n,f,s) for s in NEW_SEEDS for n in SIZES for f in (*FAMILIES,"xy")]
    return dict(audit=old,dev=[j for j in old if j[2] in ARCHIVE_SEEDS[:3]],blind=new,confirm=new)


def check_implementation():
    sanity()
    for n,f in ((4,"ising"),(6,"xxz"),(8,"brick"),(10,"xy")):
        for c in conditions(113,"train",True):
            x,h=propagate(n,f,113,c,9,rng(113,77))
            replay,_=propagate(n,f,113,c,len(h),history=h)
            np.testing.assert_allclose(replay,x,rtol=4e-5,atol=1e-6)
            np.testing.assert_allclose(np.linalg.norm(replay,axis=1),1,atol=1e-5)
            a,o=readout(x,n,rng(311,44))
            t,rows=targets(n,f,113,c,(h,a,o),len(h))
            same=t["true"].numpy()[t["inv"]]
            np.testing.assert_allclose(abs((same*x.conj()).sum(1)),1,atol=1e-5)
            assert sum(r["shots"] for r in rows if r["bucket"]!="all")==len(h)


def archive_manifest(jobs):
    if ARCHIVE_KEY!="fc28335802":
        raise ValueError("Old physics and archive fingerprint mismatch")
    files=[ARCHIVE/"protocol.json",ARCHIVE/"per_instance.csv"]
    files.extend(ARCHIVE/cell_name(*j)/"shots.npz" for j in jobs)
    return {str(p.relative_to(ARCHIVE)):digest(p) for p in files}


def training_conditions(seed,quick):
    pairs=list(enumerate(conditions(seed,"train")))
    if quick:
        pairs=[(i,c) for i,c in pairs if c.instance==0 and c.time==9]
    return pairs


def fetch(root,n,f,s,stage,indexed,notify):
    if stage in ("audit","dev"):
        path=ARCHIVE/cell_name(n,f,s)/"shots.npz"
    else:
        path=root/"measurements"/(cell_name(n,f,s)+".npz")
    if path.exists():
        with np.load(path) as reader:
            return [tuple(reader[f"{k}{i}"] for k in "hao") for i,_ in indexed]
    if stage in ("audit","dev"):
        raise FileNotFoundError(path)
    arrays={}; out=[]
    for j,(i,c) in enumerate(indexed):
        notify("joint measurements",j,len(indexed))
        entry=measured(n,f,s,c,i,max(BUDGETS))
        out.append(entry)
        arrays.update({f"{k}{i}":a for k,a in zip("hao",entry,strict=True)})
    path.parent.mkdir(exist_ok=True)
    tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as fp:
        np.savez_compressed(fp,**arrays)
    tmp.replace(path)
    return out


def candidates(stage,quick,n,budget,lock):
    grid={}
    check=(4,8) if quick else STEPS
    for arm in ARMS:
        if stage=="dev":
            for d in DEPTHS:
                for lr in ((.003,) if quick else RATES):
                    grid[arm,d,lr]=set(check)
        else:
            best=lock["choices"][str(n)][str(budget)][arm]
            for d,lr,k in (lock["fixed"],(best["depth"],best["rate"],best["steps"])):
                grid.setdefault((arm,d,lr),set()).add(k)
    return [(a,d,lr,sorted(stops)) for (a,d,lr),stops in grid.items()]


def features_for(n,b,cs,data,eval_cs):
    return [dict(**asdict(c),**dict(zip(FEATS,predictions_input(n,c,cs,data)+[float(np.log2(b)/10)],strict=True)))
            for c in eval_cs]


def audit_cell(n,f,s,cs,raw,notify):
    audit=[]
    for i,(c,obs) in enumerate(zip(cs,raw,strict=True)):
        notify("replaying archive",i,len(cs))
        for b in BUDGETS:
            item,rows=targets(n,f,s,c,obs,b)
            audit.extend(dict(r,**asdict(c),budget=b,singleton_mass=item["features"][0]) for r in rows)
    return audit


def fair_view(data,arm):
    keys=["hist"]
    if arm=="born":
        keys+=["axes","out"]
    else:
        keys+=["inv",arm.rsplit("_",1)[1]]
    return [{k:r[k] for k in keys} for r in data]


def group(root,stage,job,quick):
    n,f,s=job
    folder=root/stage/cell_name(*job)
    folder.mkdir(exist_ok=True,parents=True)
    start=time.perf_counter()
    def notify(label,done,total):
        if (root/"stop.request").exists():
            raise InterruptedError("Run stopped with completed fits saved")
        try:
            save(folder/"status.json",dict(label=label,done=done,total=total))
        except PermissionError:
            pass
    with threadpool_limits(1):
        torch.set_num_threads(1)
        indexed=training_conditions(s,quick)
        cs=[c for _,c in indexed]
        raw=fetch(root,n,f,s,stage,indexed,notify)
        meta=dict(n=n,family=f,seed=s)
        if stage=="audit":
            index,c=indexed[len(indexed)//2]
            gen=rng(s,401,index)
            x,h=trajectories(n,f,s,c,128,gen)
            a,o=readout(x,n,gen)
            for actual,expected in zip(raw[len(indexed)//2],(h,a,o),strict=True):
                np.testing.assert_array_equal(actual[:128],expected)
            meta["rows"]=audit_cell(n,f,s,cs,raw,notify)
        else:
            mode="dev" if stage=="dev" else "confirm"
            eval_cs=assessment_conditions(s,mode,quick)
            if set((c.u,c.v) for c in cs)&set((c.u,c.v) for c in eval_cs):
                raise AssertionError("Training/assessment controls overlap")
            lock=None if mode=="dev" else load(root/"validation_lock.json")
            count=24 if quick else 192
            if stage=="confirm":
                blind=root/"blind"/cell_name(*job)
                expected=load(blind/"done.json")
                if expected["lock_hash"]!=digest(root/"validation_lock.json"):
                    raise RuntimeError("Forecast and scoring locks do not match")
            refs=None
            cells_times=[]
            for b in BUDGETS:
                group_start=time.perf_counter()
                if stage=="blind":
                    # Only measured histories and reconstructed entropies enter the forecast.
                    inputs=[]
                    for i,(c,(h,a,o)) in enumerate(zip(cs,raw,strict=True)):
                        notify("blind record features",i,len(cs))
                        rec,_,counts=estimate_states(product_kets(a[:b],o[:b]),codes(h[:b]))
                        inputs.append(dict(features=[float(counts[counts==1].sum()/b),
                                    float(np.average(entropy(rec,n),weights=counts))]))
                    features=features_for(n,b,cs,inputs,eval_cs)
                    write_once(folder/f"forecast-{b}.json",dict(group=dict(meta,budget=b),rows=forecast(features,lock)))
                    continue
                data=[]
                for i,(c,obs) in enumerate(zip(cs,raw,strict=True)):
                    notify("matched targets",i,len(cs))
                    data.append(targets(n,f,s,c,obs,b)[0])
                features=features_for(n,b,cs,data,eval_cs)
                write_once(folder/f"inputs-{b}.json",dict(budget=b,rows=features))
                if stage=="confirm":
                    saved=load(blind/f"forecast-{b}.json")["rows"]
                    np.testing.assert_allclose([[r[k] for k in FEATS] for r in saved],
                                               [[r[k] for k in FEATS] for r in features],atol=1e-7)
                prep=time.perf_counter()-group_start
                bank=HistoryBank(n,cs,[d["hist"].numpy() for d in data])
                if refs is None:
                    notify("independent reference",0,1)
                    refs=references(n,f,s,eval_cs,count)
                controls=folder/f"controls-{b}.json"
                if not controls.exists():
                    save(controls,dict(budget=b,rows=simple_controls(n,cs,data,eval_cs,refs,s,count)))
                grid=candidates(stage,quick,n,b,lock)
                for j,(a,d,lr,stops) in enumerate(grid):
                    path=folder/f"fit-{b}-{a}-{d}-{lr}.json"
                    if path.exists():
                        continue
                    label=f"{b} {a} d{d} {j+1}/{len(grid)}"
                    notify(label,0,max(stops))
                    before=time.perf_counter()
                    curves=train(n,s,cs,fair_view(data,a),bank,eval_cs,refs,a,d,lr,stops,count,
                                 lambda t:notify(label,t,max(stops)))
                    save(path,dict(arm=a,depth=d,rate=lr,budget=b,curves=curves,
                                   wall=time.perf_counter()-before,peak_mib=measure_peak()))
                cells_times.append(dict(budget=b,prep_seconds=prep))
            meta["preparation"]=cells_times
            if lock is not None:
                meta["lock_hash"]=digest(root/"validation_lock.json")
        meta.update(seconds=time.perf_counter()-start,peak_mib=measure_peak())
        save(folder/"done.json",meta)


def dispatch(pool,workers,root,stage,jobs,quick,progress):
    base=root/stage
    base.mkdir(exist_ok=True)
    queue=iter([j for j in jobs if not (base/cell_name(*j)/"done.json").exists()])
    active={}
    while True:
        while len(active)<workers:
            j=next(queue,None)
            if j is None:
                break
            active[pool.submit(group,root,stage,j,quick)]=j
        if not active:
            return
        done,_=wait(active,timeout=.8,return_when=FIRST_COMPLETED)
        for task in done:
            task.result()
            del active[task]
            progress.done+=1
        labels=[]
        for j in active.values():
            try:
                st=load(base/cell_name(*j)/"status.json")
                labels.append(f"{j[0]}q/{j[1]} {st['label']} {st['done']}/{st['total']}")
            except (OSError,ValueError):
                labels.append(f"{j[0]}q/{j[1]} starting")
        progress.show(f"{stage} "+ " | ".join(labels))


def run(workers,quick):
    jobs=cells(quick)
    manifest=archive_manifest(jobs["audit"])
    signature=hashlib.sha256("".join([*(digest(ROOT/f) for f in SOURCE_FILES),
                                      *manifest.values()]).encode()).hexdigest()[:10]
    root=ROOT/"results"/f"mechanism-{'pilot' if quick else 'full'}-{signature}"
    root.mkdir(exist_ok=True,parents=True)
    with FileLock(str(root/"active.lock"),timeout=0):
        total=sum(map(len,jobs.values()))
        completed={stage:sum((root/stage/cell_name(*j)/"done.json").exists() for j in group_jobs)
                   for stage,group_jobs in jobs.items()}
        start=time.perf_counter()
        progress=Progress(sum(completed.values()),total)
        print(root,flush=True)
        progress.show("checking replay, sources and archive identity")
        pool=None
        try:
            (root/"stop.request").unlink(missing_ok=True)
            check_implementation()
            write_once(root/"protocol.json",dict(archive=manifest,arms=list(ARMS),group_jobs={k:[list(j) for j in v] for k,v in jobs.items()},
                  primary="selected AR reconstructed minus validation-best practical comparator at pi/8, 1024 shots",
                  mechanism="fixed six layers, .003, final checkpoint; (ARrec-ARtrue)-(pairedRec-pairedTrue)",
                  rates=[.003] if quick else list(RATES),depths=list(DEPTHS),checkpoints=[4,8] if quick else list(STEPS),
                  hypothesis="Six-layer package: raw Born wins at zero, reconstructed AR wins at pi/8 and pi/4; XY exploratory transfer",
                  features=FEATS,selection="fit configuration: mean validation entropy W1, equal contexts; practical comparator: lowest validation W1 at pi/8 among these configurations",
                  estimands="primary half-cut Renyi2; adjacent cut W1, Pauli second moments, unbiased projective energy secondary",
                  decision="primary superiority only if upper paired seed bootstrap 95% limit is below zero; other contrasts exploratory. Do not infer full-state superiority from entropy alone.",
                  updates="same 16 encoded histories per update. AR and MMD resample an independent 16 targets from the same finite records, supervised and Born objectives use the paired 16. No additional preparations.",
                  resource="training from identical random local Pauli records, ideal validation auxiliary, ideal targets diagnostic only"))
            pool=ProcessPoolExecutor(max_workers=workers)
            for stage in ("audit","dev","blind","confirm"):
                progress=Progress(completed[stage],len(jobs[stage]))
                progress.show(stage+" (stage ETA)")
                dispatch(pool,workers,root,stage,jobs[stage],quick,progress)
                if stage=="audit":
                    archive_tables(root)
                    retrospective(root,ARCHIVE)
                if stage=="dev" and not (root/"validation_lock.json").exists():
                    freeze(root,quick)
                progress.show(stage+" complete",final=True)
            progress=Progress(total,total)
            progress.start=start
            progress.show("building tables and report")
            summarize(root,load(root/"validation_lock.json"),quick)
            if sum(completed.values())<total:
                save(root/"timing.json",dict(wall=time.perf_counter()-start,workers=workers,
                     completed=total-sum(completed.values()),resumed=sum(completed.values())))
            progress.show("complete",final=True)
            print(root/"report.md",flush=True)
        except BaseException as exc:
            (root/"stop.request").touch()
            progress.show(f"stopped ({type(exc).__name__})",final=True)
            raise
        finally:
            if pool is not None:
                pool.shutdown(wait=True,cancel_futures=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,choices=range(1,9),default=3)
    parser.add_argument("--calibrate",action="store_true")
    args=parser.parse_args()
    run(args.workers,args.calibrate)
