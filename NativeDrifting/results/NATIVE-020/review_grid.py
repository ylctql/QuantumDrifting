"""Audit the archived NATIVE-014 shared development grid, without retraining."""
from dataclasses import replace
from pathlib import Path
from io import StringIO
import csv
import sys
OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT/"research"))
import shared_comparison as old
import numpy as np
from curve_progress import Progress
from curve_report import atomic
from curve_score import WEIGHTS, CELLS
io = old.io


def main():
    base = ROOT/"runs/NATIVE-014/ead2a983c885ac2b"
    spec = io.read(ROOT/old.SPEC)
    lock = io.read(base/"configuration-lock.json")
    assert io.read(base/"manifest.json") == old.manifest()
    sig = io.digest(io.canonical(old.manifest()))
    assert sig[:16] == base.name
    jobs = [j for j in old.build_jobs(spec, "development", spec["development_teachers"], 1) if j.arch=="shared"]
    rows = []
    with Progress("Check grid", len(jobs)) as bar:
        for j in jobs:
            panel = lock[str(j.cell)]["panel"]
            job = replace(j, stage=f"rescore-{panel}",panel=panel)
            record = old.read_receipt(base/job.stage/(j.key+".json"),sig,job)
            assert tuple(record["config"]) == j.config
            rate, local, batch = j.config
            chosen = lock[str(j.cell)]["choices"][old.arm_key(j.k,j.arch,j.rule)]
            for snap in record["curve"]:
                scores = snap["scores"]
                rows.append(dict(cell=j.cell,task="%s-%dq"%CELLS[j.cell],k=j.k,rule=j.rule,
                                 teacher_id=j.instance,candidate=j.candidate,chosen=chosen,lr=rate,
                                 local=int(local),batch=batch,shots=32//batch,cap_teacher=snap["budget"],
                                 updates=snap["updates"],used=snap["paid"]["inverse"],
                                 S=np.mean([v["energy"] for v in scores]),matching=np.mean([v["ot"] for v in scores])))
            bar.advance()
    assert len(rows)==3840*4
    txt=StringIO()
    writer=csv.DictWriter(txt,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic(OUT/"grid.csv",txt.getvalue().encode())
    for rule in ("ot","qdm"):
        for lr in (.03,.15):
            group=[r for r in rows if r["rule"]==rule and r["lr"]==lr and r["chosen"]%4==r["candidate"]%4]
            for cap in spec["budgets"]:
                sample=[r for r in group if r["cap_teacher"]==cap]
                assert len(sample)==240
                print(rule,lr,cap,"S / matching",*(round(sum(r[k]*WEIGHTS[r["cell"]] for r in sample)/24,5)
                                                     for k in ("S","matching")))


if __name__=="__main__":
    main()
