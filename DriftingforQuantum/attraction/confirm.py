"""Fresh paired runs to check the learning-rate boundary and two field ablations."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import run as ex
import numpy as np


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--workers",type=int,default=6)
    args=ap.parse_args()
    methods=ex.METHODS+("row","attract")
    rates=ex.RATES+(.24,.40)
    plan=dict(timing="after original test: all four methods selected upper learning-rate bound",
              tuning="same old four independent tuning seeds; 4 rates x 2 kernel settings for every method",
              seeds=list(range(1501,1521)),cases="same two tasks x both sizes",budget=81920,
              checks="Independently tuned section 3 row-normalized centers, independently tuned attraction-only ablation; same decision thresholds against original three baselines.")
    path=ex.OUT/"confirmation_protocol.json"; buf=json.dumps(plan,indent=2)
    if path.exists() and path.read_text()!=buf:
        raise RuntimeError("Stored confirmation protocol differs.")
    path.write_text(buf)
    with ProcessPoolExecutor(args.workers) as pool:
        jobs=[("extended",n,t,m,s,lr,k) for n,t,m,s,lr,k in product(ex.SIZES,ex.TASKS,methods,ex.TUNE,rates,range(2))
              if m not in ex.METHODS or lr not in ex.RATES]
        runs=ex.run_batch(pool,jobs,"extra_tuning")
        runs.extend(json.loads(line) for line in (ex.OUT/"tune.jsonl").read_text().splitlines())
        hyper={}
        for n,t,m in product(ex.SIZES,ex.TASKS,methods):
            scores={}
            for r in runs:
                if (r["n"],r["task"],r["method"])==(n,t,m):
                    scores.setdefault((r["lr"],r["scale"]),[]).append(r["checkpoints"][-1]["w2"])
            assert len(scores)==8 and all(len(v)==4 for v in scores.values())
            hyper[n,t,m]=min(sorted(scores),key=lambda a:np.mean(scores[a]))
        (ex.OUT/"confirm_chosen.json").write_text(json.dumps({f"{n}/{t}/{m}":v for (n,t,m),v in hyper.items()},indent=2))
        jobs=[("confirm",n,t,m,s,*hyper[n,t,m]) for n,t,m,s in product(ex.SIZES,ex.TASKS,methods,plan["seeds"])]
        ex.run_batch(pool,jobs,"confirm")
    print("Fresh-seed confirmation and ablations complete.",flush=True)


if __name__=="__main__":
    try:
        main()
    except (Exception,KeyboardInterrupt) as exc:
        print(f"Stopped ({type(exc).__name__}): {exc}. Finished trials saved.",flush=True)
        raise
