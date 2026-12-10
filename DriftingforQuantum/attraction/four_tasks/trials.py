"""Shared generator, finite-shot training and split-specific evaluation."""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
import sys
import time
from pathlib import Path
from functools import lru_cache
import numpy as np
from numba import njit

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from circuit import layout,blocks,sample_feature,exact_feature,readout,marginal
from objectives import direction
from problems import CASES,DISCRETE,WCOUNT,problem,w2,outcomes

METHODS=("drift","mmd","sinkhorn","ratio")
SIZES=(6,8)
RATES=(.05,.12,.28)
TUNE=(101,102,103)
TEST=tuple(range(501,513))
STEPS=80
CHECK=(0,10,20,40,60,80)
BATCH=16
TRAIN_SHOTS=81920


@lru_cache(maxsize=1)
def encoder_basis():
    rng=np.random.default_rng(5802)
    return rng.normal(0,.8,(4,12)),rng.normal(0,.5,12)


def basis(rng,size):
    z=rng.normal(size=(size,4)); weights,bias=encoder_basis()
    return np.ascontiguousarray(np.column_stack([z,np.tanh(z@weights+bias)]))


def observables(case,n):
    d=n if case in DISCRETE else (4 if case=="digits" else 2)
    perm,signs,subset=layout(n)
    return perm,np.ascontiguousarray(signs[:,:d]*np.sqrt(signs.shape[1]/d)),np.ascontiguousarray(subset[:d])


@njit(cache=True)
def angle_vjp(theta,angles,signs,subset,field,uniforms,exact=False):
    """Jacobian-vector products per latent, reused for the classical input angles."""
    out=np.zeros((len(angles),8))
    for j in range(8):
        for k in range(2):
            shifted=theta.copy(); sg=1-2*k; shifted[j]+=sg*np.pi/2
            for i in range(len(angles)):
                p=blocks(shifted,angles[i])
                f=exact_feature(p,subset) if exact else sample_feature(p,uniforms[j,k,i],signs)
                out[i,j]+=.5*sg*np.dot(f,field[i])
    return out


def run_trial(job):
    start=time.perf_counter(); cpu=time.process_time()
    stage,case,n,method,seed,lr,scale=job
    train,truth,info=problem(case,n,seed,stage=="tune")
    g=[np.random.default_rng(s) for s in np.random.SeedSequence([906,CASES.index(case),n,seed]).spawn(6)]
    init,prior,datagen,forward,shifts,evaluate=g
    theta=init.normal(.6,.35,8)
    encoder=init.normal(0,.24,(16,n))
    par=np.r_[theta,encoder.ravel()]
    second=np.zeros_like(par); first=np.zeros_like(par)
    perm,signs,sub=observables(case,n)
    eval_basis=basis(evaluate,2048)
    eval_draws=evaluate.random((WCOUNT,32,n//2))
    dummy=np.empty((0,0,0)); records=[]
    for step in range(STEPS+1):
        theta=par[:8]; encoder=par[8:].reshape(16,n)
        if step in CHECK:
            angles=eval_basis@encoder
            if case in DISCRETE:
                distribution=marginal(theta,angles,perm)
                metrics=outcomes(case,None,info,distribution)
            else:
                samples=readout(theta,angles,signs,sub,dummy,True)
                measured=readout(theta,angles[:WCOUNT],signs,sub,eval_draws,False)
                metrics=outcomes(case,samples,info)
                metrics.update(primary=w2(samples[:WCOUNT],truth),readout32_w2=w2(measured,truth))
            assert all(np.isfinite(v) for v in metrics.values())
            records.append({**{k:float(v) for k,v in metrics.items()},"step":step,"shots":step*1024})
        if step==STEPS:
            break
        inp=basis(prior,BATCH); angles=inp@encoder
        y=train[datagen.integers(len(train),size=BATCH)]
        x=readout(theta,angles,signs,sub,forward.random((BATCH,32,n//2)),False)
        vec=direction(method,x,y,scale)
        grad=angle_vjp(theta,angles,signs,sub,vec,shifts.random((8,2,BATCH,2,n//2)))
        gp=np.r_[grad.mean(0),(inp.T@grad[:,:n]/BATCH).ravel()]
        t=step+1; first=.9*first+.1*gp; second=.999*second+.001*gp**2
        rate=lr*(.1+.45*(1+np.cos(np.pi*step/(STEPS-1))))
        par+=rate*(first/(1-.9**t))/(np.sqrt(second/(1-.999**t))+1.e-8)
    return dict(job=job,records=records,wall_s=time.perf_counter()-start,cpu_s=time.process_time()-cpu)


def verify():
    from validate import validate
    validate()
    from problems import bit_target,digits_data
    coords,labels,tr,va,te,clf=digits_data()
    assert len(set(tr)&set(va))==len(set(tr)&set(te))==len(set(va)&set(te))==0
    assert len(tr)+len(va)+len(te)==len(labels) and len(va)>=WCOUNT and len(te)>=WCOUNT
    rng=np.random.default_rng(337)
    for n in SIZES:
        for case,want in [("bars",2**2+2**(n//2)-2),("parity",2**(n-1))]:
            _,p=bit_target(case,n)
            assert np.count_nonzero(p)==want and np.isclose(p.sum(),1)
        _,s,sub=observables("digits",n)
        inp=basis(rng,6); theta=rng.normal(size=8); enc=rng.normal(0,.3,(16,n))
        d=rng.normal(size=(6,s.shape[1])); emp=np.empty((0,0,0)); e=rng.normal(size=enc.shape)
        g=angle_vjp(theta,inp@enc,s,sub,d,np.empty((0,0,0,0,0)),True)
        def objective(a):
            return (readout(theta,inp@a,s,sub,emp,True)*d).sum()/len(d)
        finite=(objective(enc+1.e-5*e)-objective(enc-1.e-5*e))/2.e-5
        assert abs(finite-(inp.T@g[:,:n]*e).sum()/len(d))<1.e-7
    assert BATCH*(32+8*2*2)*STEPS==TRAIN_SHOTS
