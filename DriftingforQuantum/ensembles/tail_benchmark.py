"""Independent confirmation of lower-tail accuracy at equal training time."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import hashlib
import os
from time import perf_counter

for var in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[var]="1"

import numpy as np
import torch
from filelock import FileLock
from threadpoolctl import threadpool_limits
from benchmark import ROOT, measure_peak, save
from conditional_benchmark import FILES, FAMILIES, contexts, notify, raw_data
from conditional_trial import objective, outputs, test_conditions
from mechanism_analysis import load
from mechanism_benchmark import cell_name, digest, write_once
from scale_study import pauli_actions
from tail_analysis import RATES, curve_file, freeze, report
from tail_study import exact_targets, full_record_features, references, site_purity
from unravel_console import Progress
from unravel_fit import Circuit, HistoryBank, measured_bank, rng
from unravel_source import entropy


CAP={4:4.,6:6.,8:11.,10:27.}
PILOT_CAP={4:.25,6:.35,8:.6,10:1.25}


def jobs(stage,pilot):
    families=FAMILIES[:-1] if stage=="dev" else FAMILIES
    if pilot:
        cells=[(n,f,32731 if stage=="dev" else 32741)
               for n,f in zip((4,6,8,10),(*families[:3],families[-1]),strict=True)]
        return cells+([(4,"ising",32732)] if stage=="dev" else [])
    seeds=range(32801,32804) if stage=="dev" else range(32901,32913)
    return [(n,f,s) for s in seeds for f in families for n in (10,4,8,6)]


def arrays(path,**values):
    tmp=path.with_suffix(".part")
    with tmp.open("wb") as fp:
        np.savez_compressed(fp,**values)
    tmp.replace(path)


def coordinates(cs):
    return np.array([(c.u,c.v,c.time,c.angle) for c in cs])


def fit(path,n,s,arm,rate,data,cs,eval_cs,histories,cap,match=None):
    if path.exists():
        return
    begin=perf_counter()
    actions=pauli_actions(n)
    def reset():
        torch.manual_seed(s+974)
        model=Circuit(n,6)
        return model,torch.optim.Adam(model.parameters(),lr=rate),rng(s,975),rng(s,976)
    def update():
        j=stream.integers(len(cs))
        row=data[j]
        ix=stream.integers(len(row["hist"]),size=16)
        iy=positive.integers(len(row["hist"]),size=16)
        output=model(cs[j],row["hist"][ix])
        loss=objective(arm,output,row["states"][row["inverse"][iy]],actions)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
        opt.step()
    model,opt,stream,positive=reset()
    update()
    model,opt,stream,positive=reset()
    pars=list(model.parameters())
    warm=perf_counter()-begin
    checkpoints=[]; seconds=0.; steps=0
    def snapshot():
        return [p.detach().clone() for p in pars]
    # Save the state before a crossing update. Scoring runs after all timing.
    while len(checkpoints)<2:
        start=perf_counter()
        before=snapshot()
        update()
        end=seconds+perf_counter()-start
        if match is None:
            while len(checkpoints)<2 and end>=(.5,1.)[len(checkpoints)]*cap:
                checkpoints.append((steps,seconds,before))
        else:
            while len(checkpoints)<2 and steps==match[len(checkpoints)]:
                checkpoints.append((steps,seconds,before))
        steps+=1
        seconds=end
    if checkpoints[0][0]<1:
        raise RuntimeError("Training clock too short for a complete update")
    reached=[item[0] for item in checkpoints]
    if match is not None and reached!=match:
        raise ValueError("Exact-label and measured-label updates are not paired")
    if match is None and any(item[1]>f*cap for item,f in zip(checkpoints,(.5,1.),strict=True)):
        raise ValueError("Scored update exceeded its training time limit")
    q=[]; p=[]; generate=[]; score=[]
    with torch.no_grad():
        for _,_,state in checkpoints:
            for par,val in zip(pars,state,strict=True):
                par.copy_(val)
            energies=[]; purities=[]; gen_s=0.; score_s=0.
            for c,h in zip(eval_cs,histories,strict=True):
                a=perf_counter()
                out=outputs(model,c,h)
                b=perf_counter()
                energies.append(entropy(out,n))
                purities.append(site_purity(out,n).mean())
                gen_s+=b-a
                score_s+=perf_counter()-b
            q.append(energies); p.append(purities); generate.append(gen_s); score.append(score_s)
    if not np.isfinite(q).all() or not np.isfinite(p).all():
        raise FloatingPointError("Nonfinite predictions at a scored checkpoint")
    arrays(path,entropy=q,purity=p,generate_s=generate,score_s=score,
           steps=[x[0] for x in checkpoints],seconds=[x[1] for x in checkpoints],
           timed_work_s=seconds,warm_s=warm,fit_wall_s=perf_counter()-begin)


def group(root,stage,job,pilot,rules):
    n,f,s=job
    folder=root/stage/cell_name(*job)
    folder.mkdir(exist_ok=True,parents=True)
    def progress(label,at=0,total=1):
        notify(folder,root,label,at,total)
    with threadpool_limits(limits=1):
        torch.set_num_threads(1)
        cap=(PILOT_CAP if pilot else CAP)[n]
        count=32 if pilot else 384
        indexed=contexts(s,pilot)
        cs=[c for _,c in indexed]
        ev=[c for c in test_conditions(s,False) if c.angle==.5 and (not pilot or c.time==6)]
        assert not {(c.u,c.v) for c in cs}&{(c.u,c.v) for c in ev}
        by_index={}; raw_times={}; recon_times={}; hashes={}
        for name,in_middle in (("middle",True),("other",False)):
            part=folder/name
            part.mkdir(exist_ok=True)
            ix=[(i,c) for i,c in indexed if (c.angle==.5)==in_middle]
            start=perf_counter()
            raw=raw_data(part,n,f,s,ix,progress)
            if not (part/"cost.json").exists():
                save(part/"cost.json",dict(seconds=perf_counter()-start))
            raw_times[name]=load(part/"cost.json")["seconds"]
            hashes[name]=digest(part/"train.npz")
            progress("reconstruction "+name)
            start=perf_counter()
            block,_=measured_bank(n,[c for _,c in ix],raw,1024)
            recon_times[name]=perf_counter()-start
            by_index.update({i:d for (i,_),d in zip(ix,block,strict=True)})
        data=[by_index[i] for i,_ in indexed]
        start=perf_counter()
        bank=HistoryBank(n,cs,[d["hist"].numpy() for d in data])
        recon=sum(recon_times.values())+perf_counter()-start
        save(folder/"raw_cost.json",dict(seconds=sum(raw_times.values()),middle=raw_times["middle"]))
        start=perf_counter()
        histories=[bank.sample(c,count,rng(s,4214,i)) for i,c in enumerate(ev)]
        history_s=perf_counter()-start
        if not (folder/"meta.npz").exists():
            progress("independent references")
            start=perf_counter()
            refs=references(n,f,s,ev,count)
            ref_s=perf_counter()-start
            start=perf_counter()
            records=[(d["hist"].numpy(),d["axes"],d["outcome"]) for d in data]
            full_x=full_record_features(n,coordinates(cs),records,coordinates(ev),f)
            full_prep=perf_counter()-start
            start=perf_counter()
            mid=[(c,d) for c,d in zip(cs,data,strict=True) if c.angle==.5]
            et=np.stack([entropy(d["states"].numpy(),n)[d["inverse"]] for _,d in mid])
            arrays(folder/"meta.npz",**refs,train_entropy=et,repeat_mass=[d["repeat_mass"] for _,d in mid],
                   full_x=full_x,full_prep_s=full_prep,train_shots=sum(len(h) for h,_,_ in records),
                   train=coordinates([c for c,_ in mid]),test=coordinates(ev),direct_prep_s=perf_counter()-start,
                   recon_s=recon,middle_recon_s=recon_times["middle"],ref_s=ref_s,history_s=history_s)
        arms=("ar","mmd") if s%2 else ("mmd","ar")
        if stage=="dev":
            requests=[(a,r) for r in (RATES if s%2 else RATES[::-1]) for a in arms]
        else:
            rule=rules[str(n)]
            requests=[(a,r) for a in arms for r in sorted({rule[k][a][0] for k in ("main","opt","app")})]
        for i,(a,r) in enumerate(requests):
            progress(f"measured {a} lr={r}",i,len(requests))
            fit(curve_file(folder,"rec",a,r),n,s,a,r,data,cs,ev,histories,cap)
        if stage=="confirm" and not (folder/"exact_cost.json").exists():
            progress("same-history exact replay")
            start=perf_counter()
            oracle=exact_targets(n,f,s,cs,data)
            prep=perf_counter()-start
            for a in arms:
                r=rule["main"][a][0]
                with np.load(curve_file(folder,"rec",a,r)) as z:
                    steps=z["steps"].tolist()
                progress(f"exact {a} lr={r}")
                fit(curve_file(folder,"exact",a,r),n,s,a,r,oracle,cs,ev,histories,cap,steps)
            save(folder/"exact_cost.json",dict(seconds=prep))
        save(folder/"done.json",dict(peak_mib=measure_peak(),raw_hashes=hashes))


def dispatch(pool,root,stage,work,pilot,workers,rules=None):
    pending=[j for j in work if not (root/stage/cell_name(*j)/"done.json").exists()]
    # Create the shared parent once before Windows starts concurrent cell writers.
    stage_dir=root/stage
    stage_dir.mkdir(exist_ok=True)
    for job in pending:
        (stage_dir/cell_name(*job)).mkdir(exist_ok=True)
    progress=Progress(len(work)-len(pending),len(work))
    active={}; remaining=iter(pending)
    try:
        while True:
            while len(active)<workers:
                j=next(remaining,None)
                if j is None:
                    break
                active[pool.submit(group,root,stage,j,pilot,rules)]=j
            if not active:
                break
            ready,_=wait(active,timeout=.65,return_when=FIRST_COMPLETED)
            for fut in ready:
                fut.result()
                del active[fut]
                progress.done+=1
            labels=[]
            for j in active.values():
                try:
                    st=load(root/stage/cell_name(*j)/"status.json")
                    labels.append(f"{j[0]}q {st['label']} {st['current']}/{st['total']}")
                except (ValueError,OSError):
                    labels.append(f"{j[0]}q starting")
            progress.show(stage+" "+" | ".join(labels))
        progress.show(stage+" complete",final=True)
    except BaseException:
        (root/"stop.request").touch()
        progress.show(stage+" stopped",final=True)
        raise


def run(pilot,workers):
    files=(*FILES,"tail_study.py","tail_analysis.py","tail_benchmark.py","tail_protocol.md")
    key=hashlib.sha256("".join(digest(ROOT/p) for p in files).encode()).hexdigest()[:10]
    root=ROOT/"results"/f"tail-{'pilot' if pilot else 'full'}-{key}"
    root.mkdir(exist_ok=True,parents=True)
    dev,confirm=jobs("dev",pilot),jobs("confirm",pilot)
    with FileLock(str(root/"active.lock"),timeout=0):
        print(root,flush=True)
        (root/"stop.request").unlink(missing_ok=True)
        write_once(root/"protocol.json",dict(signature=key,workers=workers,
                   dev=list(map(list,dev)),confirm=list(map(list,confirm)),
                   design=(ROOT/"tail_protocol.md").read_text(encoding="utf8")))
        start=perf_counter()
        count_before=sum(1 for _ in root.glob("*/*/done.json"))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            dispatch(pool,root,"dev",dev,pilot,workers)
            write_once(root/"selection.json",freeze(root,dev))
            rules=load(root/"selection.json")
            dispatch(pool,root,"confirm",confirm,pilot,workers,rules)
        report(root,dev,confirm,rules,pilot)
        if count_before<len(dev)+len(confirm):
            save(root/"timing.json",dict(wall_s=perf_counter()-start,workers=workers,
                 previously_complete=count_before))
        print(root/"report.md",flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--calibrate",action="store_true")
    ap.add_argument("--workers",type=int,choices=range(1,9),default=3)
    args=ap.parse_args()
    run(args.calibrate,args.workers)
