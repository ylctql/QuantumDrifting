"""Independent confirmation after the first experiment. Run after experiment.py."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import experiment as ex
import numpy as np

FRESH = tuple(range(701,721))
METHODS = ex.METHODS + ("drift_weighted",)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=6)
    args=parser.parse_args()
    candidates=list(product(ex.LEARNING_RATES,(0,1)))
    plan={"timing":"Written after primary outcomes, before confirmation runs",
          "questions":["Does changing projection rescue the same local flow?",
                       "Does removing flux and projection retain the double-mode improvement on fresh seeds?",
                       "Does the double-mode finding transfer to a third 8-qubit circuit and target?"],
          "seeds":FRESH,"sizes":[6,8],"third_task":"two separate star-entangled blocks, unequal latent branch weights and nonzero alternating readout rotations; use modes hyperparameters unchanged",
          "primary_rules":"Same 20 percent, paired 95 percent CI and .03 guardrail as original; results exploratory with respect to the original protocol."}
    file=ex.OUT/"confirmation_protocol.json"
    serialized=json.dumps(plan,indent=2)
    if file.exists() and file.read_text()!=serialized:
        raise RuntimeError("Stored confirmation protocol differs.")
    file.write_text(serialized)
    chosen=json.loads((ex.OUT/"chosen.json").read_text())
    tune=[("tune2",6,t,"drift_weighted",s,lr,k,False,False)
          for t,s,(lr,k) in product(ex.TASKS,ex.TRAIN_SEEDS,candidates)]
    with ProcessPoolExecutor(args.workers) as pool:
        ex.batch(pool,tune,"tuning2.csv","Projection tuning")
        with (ex.OUT/"tuning2.csv").open(newline="") as f:
            rows=[r for r in csv.DictReader(f) if int(r["step"])==ex.STEPS]
        for task in ex.TASKS:
            def score(pair):
                lr,k=pair
                return np.mean([float(r["tv"]) for r in rows if r["task"]==task and float(r["lr"])==lr and int(r["scale"])==k])
            chosen[task+"/drift_weighted"]=min(candidates,key=score)
        (ex.OUT/"chosen_confirm.json").write_text(json.dumps(chosen,indent=2))
        cases=[(6,"modes"),(8,"modes"),(6,"parity"),(8,"parity"),(8,"blocks")]
        jobs=[]
        for (n,t),m,s in product(cases,METHODS,FRESH):
            tuning_task="modes" if t=="blocks" else t
            jobs.append(("confirm",n,t,m,s,*chosen[tuning_task+"/"+m],False,False))
        ex.batch(pool,jobs,"confirmation.csv","Fresh-seed confirmation")
    print("Independent confirmation complete.",flush=True)


if __name__=="__main__":
    try:
        main()
    except (KeyboardInterrupt,Exception) as exc:
        print(f"Stopped: {type(exc).__name__} {exc}. Finished trials are saved.",flush=True)
        raise
