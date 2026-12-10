"""Prepare ISING-002, or explicitly run its preregistered source-level comparison."""
import argparse
import hashlib
import json
from pathlib import Path
import time

from benchmark import save
from filelock import FileLock
import numpy as np
import torch
import scipy
from threadpoolctl import threadpool_limits

from ising_phase_training import source
from ising_span import experiment, geometry
from unravel_console import Progress


HERE = Path(__file__).resolve().parent
OLD = HERE/"results"/"ising-phase-7d8a465613f8"
CASES = [(n,h,81200+100*i+10*j+r, (.75,.25)[r%2])
         for i,n in enumerate((6,8)) for j,h in enumerate((.70,.80)) for r in range(4)]


def directory():
    files = [Path(__file__), HERE/"ising_span.py", HERE/"ising_phase_training.py", HERE/"models.py",
             HERE/"data.py", HERE.parent/"research/cards/ISING-002.md"]
    spec = dict(inputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                cases=CASES, versions=[str(torch.__version__),np.__version__,scipy.__version__])
    sig = hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:12]
    folder = HERE/"results"/f"ising-span-{sig}"
    folder.mkdir(parents=True,exist_ok=True)
    return folder,spec


def retrospective():
    files = sorted(OLD.glob("test-*.json"))+sorted(OLD.glob("balanced-*.json"))
    if len(files)!=14:
        raise ValueError("The 14 ISING-001 scoring packets are required for retrospective analysis")
    rows = []
    for path in files:
        p=json.loads(path.read_text(encoding="utf-8"))
        n,h = p["n"],p["h"]
        truth, _, mag, _ = source(n,h)
        _,upper = geometry(truth,mag)
        mask = np.abs(1-2*np.arange(n+1)/n)<=.25
        scores = {m:float(np.asarray(xs["128"]["hist"])[mask].sum()-upper)
                  for m,xs in p["results"].items()}
        rows.append(dict(seed=p["seed"],n=n,h=h,stage=p["stage"],upper=upper,
                         source_middle=float(np.asarray(p["target_hist"])[mask].sum()),
                         initial_w=float(np.asarray(p["results"]["drift"]["0"]["hist"])[mask].sum()-upper),
                         scores=scores,file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    return rows


def summarize(packets):
    comparisons=[]
    for p in packets:
        for condition, result in p["conditions"].items():
            rows=result["rows"]
            drift,mmd,frozen = (rows["quota_"+m] for m in ("drift","mmd","frozen"))
            gap=drift["witness"]-mmd["witness"]
            comparisons.append(dict(n=p["n"],h=p["h"],seed=p["seed"],condition=condition,
                witness=drift["witness"], vs_mmd=gap, leakage=drift["leakage"],
                frozen_w=frozen["witness"], equal_start_w=rows["equal_drift"]["witness"],
                quota_tv=drift["quota_tv"], crossed=drift["labels_crossed"],
                middle_visits=drift["labels_visited_middle"],
                passed=bool(frozen["witness"]<=0 and drift["quota_tv"]<=1/16+1e-10
                            and drift["witness"]>.01 and gap>.01)))
    def counts(condition):
        return [sum(r["passed"] for r in comparisons if r["condition"]==condition and r["n"]==n and r["h"]==h)
                for n in (6,8) for h in (.70,.80)]
    skew,balanced=counts("skew"),counts("balanced")
    passed=sum(skew)>=13 and min(skew)>=3 and sum(balanced)>=12
    return dict(continue_to_ablation=passed,skew_passes=skew,balanced_passes=balanced,paired=comparisons)


def report(folder, result):
    verdict = ("已过预定复现门槛，可开吸引与排斥的配对消融。"
               if result["continue_to_ablation"] else "尚未通过预定的更新机制门槛。")
    lines=["# ISING-002 · 预配准后是否越过双支空间上限","",verdict,"",
           "每格 4 个独立哈密顿量。W 与方法差均以百分点列出，均值按哈密顿量等权。",
           "", "|源|N|h|通过|预配准漂移 W|漂移减 MMD|8:8 起步漂移 W|冻结 W|S 外质量|有标签换支的源|",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for group in ("skew","balanced"):
        for n,h in ((6,.7),(6,.8),(8,.7),(8,.8)):
            rs=[r for r in result["paired"] if (r["condition"],r["n"],r["h"])==(group,n,h)]
            means="|".join(f"{100*np.mean([r[k] for r in rs]):.2f}" for k in
                           ("witness","vs_mmd","equal_start_w","frozen_w","leakage"))
            lines.append(f"|{group}|{n}|{h}|{sum(r['passed'] for r in rs)}/4|{means}|{sum(r['crossed']>0 for r in rs)}/4|")
    lines+=["","W≤0 与子空间外质量 L>0 可以同时成立。离散时刻的换支记录每次 Adam 更新后采集。"]
    tmp=folder/"report.tmp"
    tmp.write_text("\n".join(lines)+"\n",encoding="utf-8")
    tmp.replace(folder/"report.md")


def run(prepare):
    folder,spec=directory()
    torch.set_num_threads(1)
    with FileLock(str(folder/"screen.lock"),timeout=0), threadpool_limits(1):
        save(folder/"manifest.json",spec)
        paths=[folder/f"source-{seed}.json" for _,_,seed,_ in CASES]
        done=0 if prepare else sum(p.exists() for p in paths)
        progress=Progress(done,3 if prepare else len(CASES))
        try:
            if prepare:
                progress.show("Earlier Ising records")
                save(folder/"retrospective.json",retrospective())
                progress.done+=1
                # Warm Adam once so cold optimizer initialization is charged only once.
                cold=time.perf_counter()
                dummy=torch.nn.Parameter(torch.zeros(1))
                opt=torch.optim.Adam([dummy]); dummy.square().sum().backward(); opt.step()
                warmup=time.perf_counter()-cold
                times=[]
                for n in (6,8):
                    start=time.perf_counter()
                    pkt=experiment(n,.76,80400+n,.75,lambda label,f:progress.show(f"time N={n} {label}",f))
                    assert all(np.isfinite(row["witness"]) and row["leakage"]>=-1e-10
                               for group in pkt["conditions"].values() for row in group["rows"].values())
                    times.append(time.perf_counter()-start)
                    progress.done+=1
                estimate=warmup+8*sum(times)
                save(folder/"timing.json",dict(seconds_by_size=times,adam_start_seconds=warmup,
                    estimated_formal_seconds=estimate,excludes="Python imports and terminal startup"))
                outcome=f"Prepared. Estimated formal work {estimate:.1f}s"
            else:
                packets=[]
                for case,path in zip(CASES,paths):
                    n,h,seed,_=case
                    if path.exists():
                        pkt=json.loads(path.read_text(encoding="utf-8"))
                    else:
                        pkt=experiment(*case,lambda label,f:progress.show(f"N={n} h={h} {seed} {label}",f))
                        save(path,pkt)
                        progress.done+=1
                    packets.append(pkt)
                res=summarize(packets)
                save(folder/"summary.json",res)
                report(folder,res)
                outcome="Completed"
        except BaseException as exc:
            progress.show("Interrupted" if isinstance(exc,KeyboardInterrupt) else "Failed",final=True)
            raise
        progress.show(outcome,final=True)
        print(folder)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare",action="store_true")
    mode.add_argument("--run",action="store_true")
    args=parser.parse_args()
    run(args.prepare)
