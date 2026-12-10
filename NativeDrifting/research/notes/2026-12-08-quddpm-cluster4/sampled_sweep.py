"""Replicate the Fig. 4-style grid with the conditioned, branch-sampled Adam trainer."""
import os
for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):os.environ[name]="1"
import json
import time
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from common import ROOT,TEST,save,states,rng
from reverse import mean_state,forward_series,gates,propagate,CZ,sample,apply
from sampled import loss_grad
from threadpoolctl import threadpool_limits

def one(seed,T,N):
    dest=ROOT/"raw"/f"adamgap-{seed}-{T}-{N}.json"
    if dest.exists():return
    with threadpool_limits(1):
        xT=states(seed,7,N,False)
        targets=forward_series(states(seed,1,N),seed,T)
        anchored=(T,N)==(20,100)
        fixed=json.loads((ROOT/"raw"/f"adam-{seed}.json").read_text())["weights"] if anchored else []
        rho=mean_state(xT);val=np.eye(16)/16;Ks=[]
        for t in range(T-1,-1,-1):
            if anchored:p=np.array(fixed[T-1-t])
            else:
                batch=xT.copy();refresh=rng(seed,800+t)
                for K in Ks:batch=sample(K,batch,refresh)
                branch=rng(seed,1000+t);p=rng(seed,500+t).normal(size=96)
                m=np.zeros_like(p);v=np.zeros_like(p)
                for j in range(1,2002):
                    _,g,_=loss_grad(p,batch,targets[t],uniform=branch.random(N))
                    m=.9*m+.1*g;v=.999*v+.001*g**2
                    p-=.0005*(m/(1-.9**j))/(np.sqrt(v/(1-.999**j))+1e-8)
            K=propagate(gates(p)[0],CZ)[-1].reshape(4,16,16).copy()
            np.testing.assert_allclose((K.conj().transpose(0,2,1)@K).sum(0),np.eye(16),atol=2e-12)
            rho,val=apply(K,rho),apply(K,val)
            Ks.append(K)
        train=float(np.linalg.norm(rho-targets[0])**2)
        valid=float(np.linalg.norm(val-mean_state(states(seed,4,16384)))**2)
        save(dest,dict(seed=seed,T=T,N=N,train=train,valid=valid,gap=valid-train))
def main():
    start=time.monotonic()
    jobs=[(s,t,n) for t,n in ((20,100),(1,100),(5,100),(10,100),(20,10),(20,30),(20,200)) for s in TEST]
    with ProcessPoolExecutor(5) as ex:
        fs=[ex.submit(one,*j) for j in jobs]
        for i,f in enumerate(as_completed(fs),1):
            f.result()
            if i%4==0:print(f"Adam grid: {i}/{len(fs)}, elapsed {time.monotonic()-start:.0f}s",flush=True)
if __name__=="__main__":main()

