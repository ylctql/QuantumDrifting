"""Locked-default comparison and finite-copy audit on the selected register generator."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import time
from benchmark import SEEDS,TASKS,evaluate,key_for,np,json,torch,threadpool_limits
from bench_data import training,target
from models import generate,train_checkpoints

def audit(model,train,beta,rng):
    """128 candidates per query; all Poisson projection tests run, even after a failure."""
    q = generate(model,rng,24)
    proposed = rng.integers(len(train),size=(len(q),128))
    f = np.clip(abs(np.einsum("bd,bkd->bk",q.conj(),train[proposed]))**2,0,1)
    repeats = rng.poisson(beta,size=proposed.shape)
    accepts = rng.binomial(repeats,1-f)==0
    hp = np.exp(beta*(np.clip(abs(q.conj()@train.T)**2,0,1)-1)).mean(1)
    return {"attempted":int(f.size),"accepted":int(accepts.sum()),"projection_copies":int(repeats.sum()),
            "pooled_expected_acceptance":float(hp.mean()),"expected_two_anchors_per_query":float((2*(1+beta/hp)).mean()),
            "no_accept_queries":int((accepts.sum(1)==0).sum())}

def one(repo,out,task,seed):
    path = Path(out)/f"control-{task}-{seed}.json"
    if path.exists(): return
    torch.set_num_threads(1)
    with threadpool_limits(1):
        selected = json.loads((Path(out)/"selection.json").read_text())["selected"][task]
        rng = lambda off: np.random.default_rng(seed+100003*off)
        data = training(repo,task,rng(1))
        refs = target(task,rng(2),400).reshape(4,100,-1)
        scores = {}
        for arm,angle in (("register",.06),("drift",0.)):
            cfg = ("2",.012,angle)
            _,model,_ = next(train_checkpoints(arm,cfg,data,seed,(240,)))
            scores[arm] = evaluate(task,generate(model,rng(3),400),refs)
        _,cfg,step = json.loads(selected["register"])
        _,net,use = next(train_checkpoints("register",tuple(cfg),data,seed,(step,)))
        measured = audit(net,data,use["beta"],rng(8))
        matched = evaluate(task,generate(net,rng(3),400),refs)
        record = {"default":scores,"audit":measured,"selected_register":matched}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record,allow_nan=False))
        tmp.replace(path)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("repo"); p.add_argument("--out",default="results"); p.add_argument("--workers",type=int,default=3)
    a = p.parse_args()
    start = time.monotonic()
    jobs = [(t,s) for s in SEEDS["test"] for t in TASKS]
    with ProcessPoolExecutor(a.workers) as ex:
        work = [ex.submit(one,a.repo,a.out,t,s) for t,s in jobs]
        for n,f in enumerate(as_completed(work),1):
            f.result()
            if n%10==0: print(f"controls {n}/{len(jobs)}, elapsed {time.monotonic()-start:.0f}s",flush=True)

if __name__=="__main__": main()

