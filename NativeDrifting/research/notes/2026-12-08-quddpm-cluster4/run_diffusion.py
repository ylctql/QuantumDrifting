"""Train independent QuDDPM replicas for the central comparison and Fig. 4-style checks."""
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):os.environ[key]="1"
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
import sys
import time
from common import ROOT,TEST,save
from reverse import run,checks
from threadpoolctl import threadpool_limits
import json

def version():
    h=hashlib.sha256()
    for f in ("common.py","reverse.py","run_diffusion.py","protocol.md"):h.update((ROOT/f).read_bytes())
    return h.hexdigest()
def do_job(seed,T,N,budget):
    path=ROOT/"raw"/f"diff-{seed}-{T}-{N}-{budget}.json"
    tag=version()
    if path.exists():
        if json.loads(path.read_text())["signature"]!=tag:raise ValueError("configuration changed")
        return
    with threadpool_limits(1):
        record=run(seed,T,N,budget,save_weights=(T,N,budget)==(20,100,120))
    record["signature"]=tag
    save(path,record)
def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("check","run","central","sweep"))
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    if a.stage=="check":
        with threadpool_limits(1):checks()
        return
    center=[(s,20,100,120) for s in TEST]
    sweep=[(s,t,n,120) for t,n in ((1,100),(5,100),(10,100),(20,10),(20,30),(20,200)) for s in TEST]
    sweep += [(s,20,100,360) for s in TEST[:2]]
    todo={"central":center,"sweep":sweep,"run":center+sweep}[a.stage]
    start=time.monotonic()
    def progress(i):
        elapsed=time.monotonic()-start
        eta=f", ETA {elapsed*(len(todo)-i)/i:.0f}s" if i else ""
        print(f"QuDDPM {a.stage} {i}/{len(todo)}, elapsed {elapsed:.0f}s{eta}",
              end="\r" if sys.stderr.isatty() and i<len(todo) else "\n",file=sys.stderr,flush=True)
    progress(0)
    with ProcessPoolExecutor(a.workers) as ex:
        jobs=[ex.submit(do_job,*j) for j in todo]
        for i,f in enumerate(as_completed(jobs),1):
            f.result()
            if i%4==0 or i==len(jobs) or sys.stderr.isatty():progress(i)
if __name__=="__main__":main()

