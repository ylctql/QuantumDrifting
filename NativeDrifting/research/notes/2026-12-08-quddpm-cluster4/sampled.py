"""QuDDPM with sampled projective branches and conditional Adam gradients."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[key]="1"
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import ROOT,rng,states,summary,TEST,save
from reverse import (gates,propagate,adjoint,CZ,mean_state,sample,forward_series,run)

def tag():
    h=hashlib.sha256()
    for n in ("sampled.py","reverse.py","common.py","followup.md"):h.update((ROOT/n).read_bytes())
    return h.hexdigest()
def loss_grad(p,x,sigma,uniform=None,fixed=None):
    n=len(x)
    u,dx,dy=gates(p)
    hist=propagate(u,CZ)
    full=(hist[-1] @ x.T).reshape(4,16,n)
    probs=(abs(full)**2).sum(1)
    if fixed is None:
        cdf=probs.cumsum(0);cdf[-1]=1
        fixed=(cdf<uniform).sum(0)
    y=full[fixed,:,np.arange(n)]/np.sqrt(probs[fixed,np.arange(n),None])
    delta=mean_state(y)-sigma
    g=y@delta.T
    cot=4/n*(g-((y.conj()*g).sum(1).real[:,None]*y))/np.sqrt(probs[fixed,np.arange(n),None])
    grad=np.empty((4,16,16),complex)
    for a in range(4):
        mask=fixed==a
        grad[a]=cot[mask].T @ x[mask].conj()
    return np.vdot(delta,delta).real,adjoint(hist,grad.reshape(64,16),u,dx,dy,CZ),fixed

def checks():
    z=rng(331,0)
    x=states(17,0,25,False);s=mean_state(states(23,1,25));p=z.normal(size=96)
    _,g,choice=loss_grad(p,x,s,uniform=z.random(len(x)))
    for _ in range(4):
        v=z.normal(size=96);v/=np.linalg.norm(v)
        fd=(loss_grad(p+1e-5*v,x,s,fixed=choice)[0]-loss_grad(p-1e-5*v,x,s,fixed=choice)[0])/2e-5
        np.testing.assert_allclose(fd,g@v,atol=1e-8)
    print("Conditional branch gradient verified",flush=True)

def train(seed):
    T,N=20,100
    checkpoint=ROOT/"raw"/f"adam-{seed}.json"
    signature=tag()
    record=json.loads(checkpoint.read_text()) if checkpoint.exists() else {"seed":seed,"signature":signature,"weights":[],"losses":[]}
    if record["signature"]!=signature:raise ValueError("Adam run signature changed")
    if "scores" in record:return
    data=states(seed,1,N);targets=forward_series(data,seed,T)
    xT=states(seed,7,N,False)
    channels=[propagate(gates(np.asarray(p))[0],CZ)[-1].reshape(4,16,16).copy() for p in record["weights"]]
    for t in range(T-len(channels)-1,-1,-1):
        x=xT.copy()
        refresh=rng(seed,800+t)
        for K in channels:x=sample(K,x,refresh)
        p=rng(seed,500+t).normal(size=96)
        m=np.zeros_like(p);v=np.zeros_like(p)
        branch_rng=rng(seed,1000+t)
        trace=[]
        for i in range(1,2002):
            loss,gradient,_=loss_grad(p,x,targets[t],uniform=branch_rng.random(N))
            m=.9*m+.1*gradient;v=.999*v+.001*gradient**2
            p-=.0005*(m/(1-.9**i))/(np.sqrt(v/(1-.999**i))+1e-8)
            if i in (1,501,1001,1501,2001):trace.append(float(loss))
        K=propagate(gates(p)[0],CZ)[-1].reshape(4,16,16)
        np.testing.assert_allclose((K.conj().transpose(0,2,1)@K).sum(0),np.eye(16),atol=2e-12)
        channels.append(K.copy())
        record["weights"].append(p.tolist());record["losses"].append(trace)
        save(checkpoint,record)
    gen=states(seed,8,400,False);sampler=rng(seed,9)
    for K in channels:gen=sample(K,gen,sampler)
    record["scores"]=summary(gen,states(seed,2,400))
    save(checkpoint,record)

def worker(seed,mode):
    with threadpool_limits(1):
        if mode=="adam":return train(seed)
        dest=ROOT/"raw"/f"diff-{seed}-20-100-360.json"
        if dest.exists():return
        from run_diffusion import do_job
        do_job(seed,20,100,360)
def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("adam","long","check"));p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    if a.mode=="check":return checks()
    start=time.monotonic()
    with ProcessPoolExecutor(a.workers) as pool:
        futures=[pool.submit(worker,s,a.mode) for s in TEST]
        if a.mode=="adam":
            from concurrent.futures import wait
            done=0;last=-1
            while done<len(futures):
                completed,pending=wait(futures,timeout=5)
                for f in completed:f.result()
                done=len(completed)
                total=sum(len(json.loads(p.read_text())["weights"]) for p in (ROOT/"raw").glob("adam-*.json"))
                elapsed=time.monotonic()-start
                if total!=last and (sys.stderr.isatty() or total==160 or last<0 or total>=last+16):
                    eta=f", ETA {elapsed*(160-total)/total:.0f}s" if total else ""
                    print(f"sampled QuDDPM {total}/160 stages, {done}/8 seeds, elapsed {elapsed:.0f}s{eta}",
                          end="\r" if sys.stderr.isatty() and total<160 else "\n",file=sys.stderr,flush=True)
                    last=total
        else:
            for i,f in enumerate(as_completed(futures),1):
                f.result()
                if i%4==0:print(f"{a.mode} {i}/8 in {time.monotonic()-start:.0f}s",flush=True)
if __name__=="__main__":main()

