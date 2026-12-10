"""Optimizer sensitivity and independently tuned short-budget check."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import experiment as ex
import numpy as np
from confirmation import METHODS


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=6)
    args=parser.parse_args()
    plan=dict(seeds=list(range(901,917)),tuning_seeds=ex.TRAIN_SEEDS,
              candidates="four existing constant rates x scales plus six cosine schedules (.035, .09, .16) x same two scales per method, 10 total",
              budgets="select at step 20 and 80 separately using tuning seeds only; 80-step cosine endpoint is 10 percent of initial step",
              threshold="first recorded TV <= .15, with fraction reaching threshold and restricted mean shots (failures capped at 81920); secondary endpoints",
              tasks="six and eight qubits on original tasks, independent four-branch transfer at eight; four-branch inherits modes hyperparameters")
    path=ex.OUT/"budget_protocol.json"
    text=json.dumps(plan,indent=2)
    if path.exists() and path.read_text()!=text:
        raise RuntimeError("Stored budget protocol differs.")
    path.write_text(text)
    tune=[("extra_cos",6,t,m,s,lr,k,False,False)
          for t,m,s,lr,k in product(ex.TASKS,METHODS,ex.TRAIN_SEEDS,(.035,.09,.16),(0,1))]
    with ProcessPoolExecutor(args.workers) as pool:
        ex.batch(pool,tune,"budget_tune.csv","Schedule tuning")
        trials=[]
        for filename in ["tuning.csv","tuning2.csv","budget_tune.csv"]:
            with (ex.OUT/filename).open(newline="") as f:
                trials.extend(csv.DictReader(f))
        choices={}
        for task,method,end in product(ex.TASKS,METHODS,(20,80)):
            data={}
            for row in trials:
                if row["task"]==task and row["method"]==method and int(row["step"])==end:
                    key=(float(row["lr"]),int(row["scale"]),"cos" if row["stage"].endswith("_cos") else "flat")
                    data.setdefault(key,[]).append(float(row["tv"]))
            assert len(data)==10 and all(len(v)==3 for v in data.values())
            choices[task,method,end]=min(sorted(data),key=lambda key:np.mean(data[key]))
        (ex.OUT/"budget_choices.json").write_text(json.dumps({f"{t}/{m}/{e}":v for (t,m,e),v in choices.items()},indent=2))
        jobs=[]
        cases=[(6,"modes"),(8,"modes"),(6,"parity"),(8,"parity"),(8,"blocks")]
        for (n,t),m,s,end in product(cases,METHODS,range(901,917),(20,80)):
            lr,scale,schedule=choices["modes" if t=="blocks" else t,m,end]
            stage=("short_" if end==20 else "long_")+schedule
            jobs.append((stage,n,t,m,s,lr,scale,False,False))
        ex.batch(pool,jobs,"budget.csv","Budget-specific confirmation")
    print("Budget check complete.",flush=True)


if __name__=="__main__":
    try:
        main()
    except (KeyboardInterrupt,Exception) as exc:
        print(f"Stopped: {type(exc).__name__} {exc}. Finished trials are saved.",flush=True)
        raise
