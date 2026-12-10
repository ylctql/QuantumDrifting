"""Fresh-sample characteristic-kernel check and center-fidelity diagnostic."""
import json
import time
from common import ROOT,states,rng,TEST,save
import numpy as np
from threadpoolctl import threadpool_limits
from models import train_checkpoints,generate
from atlas import chart_stats,fit,draw,physics
from bench_data import geometry
from reverse import propagate,gates,CZ,sample

def kernel(x,y):
    return np.exp(8*(np.clip(abs(x.conj()@y.T)**2,0,1)-1))
def umean(a):
    return (a.sum()-a.trace())/(len(a)*(len(a)-1))
def replay_circuit(weights,seed,n):
    x=states(seed,73,n,False);gen=rng(seed,74)
    for p in weights:
        K=propagate(gates(np.asarray(p))[0],CZ)[-1].reshape(4,16,16)
        x=sample(K,x,gen)
    return x
def main():
    import torch
    torch.set_num_threads(1)
    chosen=json.loads((ROOT/"selection.json").read_text())["selected"]
    results={};start=time.monotonic()
    with threadpool_limits(1):
        for j,seed in enumerate(TEST,1):
            data=states(seed,1,100);n=1200
            ref=states(seed,71,n);self_ref=umean(kernel(ref,ref))
            stats={k:chart_stats(data,k) for k in (1,8)}
            fresh={}
            for arm,key in chosen.items():
                _,cfg,last=json.loads(key)
                if arm=="original_register":
                    _,model,_=next(train_checkpoints("register",tuple(cfg),data,seed,(last,)))
                    fresh[arm]=generate(model,rng(seed,72),n)
                else:
                    k,beta=cfg
                    _,model=next(fit(arm,beta,stats[k],data,seed,(last,)))
                    fresh[arm]=draw(model,rng(seed,72),n)
            for name in ("gaussian","replay","neighbor"):
                fresh[name]=geometry(name,data,1,rng(seed,75),n)
            fresh["physics"]=physics("cluster4",data,rng(seed,76),n)
            fresh["truth"]=states(seed,77,n)
            fresh["center"]=np.tile(np.eye(16)[:1],(n,1))
            for name,path,field in (("QuDDPM",f"adam-{seed}.json","weights"),
                                    ("QuDDPM_expected",f"diff-{seed}-20-100-120.json","weights_reverse_order")):
                weights=json.loads((ROOT/"raw"/path).read_text())[field]
                fresh[name]=replay_circuit(weights,seed,n)
            results[seed]={m:{"mmd2":float(umean(kernel(x,x))+self_ref-2*kernel(x,ref).mean()),
                              "F0":float(np.mean(abs(x[:,0])**2))} for m,x in fresh.items()}
            if j%2==0:print(f"distribution check {j}/8, elapsed {time.monotonic()-start:.0f}s",flush=True)
    save(ROOT/"distribution.json",results)
if __name__=="__main__":main()

