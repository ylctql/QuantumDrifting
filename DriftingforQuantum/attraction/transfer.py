"""Locked transfer to 12 fresh teachers per task; no challenge-task tuning."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import run as ex


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--workers",type=int,default=6)
    args=ap.parse_args()
    plan=dict(timing="after confirmation: strongest numerical signal on 8-qubit two-cluster problem",
              fixed="reuse confirm_chosen.json for all four methods, both sizes, no transfer tuning",
              design="12 new circuit targets per task, 4 new paired seeds per target. Offsets uniform ±.55 radians. Vary known prior: cluster branch probability .2–.5 and noise halfwidth .32–.75, or second harmonic phase uniform ±.8 radians. All settings generated before observing transfer outcomes.",
              inference="paired seed means within teacher, paired 95% bootstrap over 12 teachers for comparisons. Exploratory stress test, separate from primary and fresh seed confirmation.")
    path=ex.OUT/"transfer_protocol.json"; buf=json.dumps(plan,indent=2)
    if path.exists() and path.read_text()!=buf:
        raise RuntimeError("Stored transfer protocol differs.")
    path.write_text(buf)
    chosen=json.loads((ex.OUT/"confirm_chosen.json").read_text())
    jobs=[("transfer",n,t,m,8000+g*10+i,*chosen[f"{n}/{t}/{m}"])
          for n,t,m,g,i in product(ex.SIZES,ex.TASKS,ex.METHODS,range(12),range(4))]
    with ProcessPoolExecutor(args.workers) as pool:
        ex.run_batch(pool,jobs,"transfer")
    print("Transfer check complete.",flush=True)


if __name__=="__main__":
    try:
        main()
    except (KeyboardInterrupt,Exception) as exc:
        print(f"Stopped ({type(exc).__name__}): {exc}. Finished trials saved.",flush=True)
        raise
