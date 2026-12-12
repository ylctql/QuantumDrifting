"""Reconstruct the shared, untrained reference on the original evaluation panels only."""
from pathlib import Path
import json
import sys

out = Path(__file__).resolve().parent
sys.path.insert(0,str(out.parents[1]/"research"))
import fair_jobs as fj
from fair_jobs import io, old
from curve_progress import Progress
from curve_score import backend, WEIGHTS
from fair_scores import Grader
from shared_circuits import Student, CELLS, rng_for
import numpy as np


def main():
    spec = io.read(io.ROOT/fj.SPEC)
    sig = old.signature(fj.manifest(spec))
    folder = fj.ROOT/sig[:16]
    if io.read(folder/"summary.json")["signature"]!=sig:
        raise ValueError("Unexpected run")
    _,jobs,base,_ = fj.source(spec)
    norms = old.denominators(base,jobs,None)
    jobs = [j for j in jobs if j.rule=="qdm"]
    rows = {f"{f}-{n}q":[] for f,n in CELLS}
    with Progress("Initial weights / CUDA",len(jobs)) as bar:
        grader = Grader(backend("cuda"),spec["panel_id"])
        for j in jobs:
            fam,n = CELLS[j.cell]
            start = rng_for(j.base,j.cell,j.instance,j.replica,j.k,1).normal(0,.2,(j.k,6*n-2))
            weights = Student("shared",start,n).weights
            scores = grader.score(j,weights,norms[j.base,j.cell,j.instance])
            rows[f"{fam}-{n}q"].append(dict(key=j.key,scores=scores))
            bar.advance()
    assert len(jobs)==320 and all(len(g)==32 for g in rows.values())
    means = {k:float(np.mean([r["scores"] for r in v])) for k,v in rows.items()}
    result = dict(signature=sig,initial=means,suite=float(WEIGHTS @ list(means.values())),
                  training_reads=0,scoring_student_events=sum(2*j.panel for j in jobs),panels=rows)
    io.publish(out/"initial.json",result)
    print(means,result["suite"])


if __name__=="__main__":
    main()
