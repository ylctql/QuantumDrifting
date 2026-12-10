"""Blind non-rigid qutrit source. Finite-shot, grouped, unlabelled tomography records.
NumPy/SciPy CPU. Run with python -B -X utf8 leakage_screen.py > leakage_screen_results.json.
"""
import itertools
import json
import math
import sys
import time

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits


SHOTS = 32
NOM = np.array([[1, np.exp(2j*np.pi*j/3), 0] for j in range(3)])/np.sqrt(2)
OUTCOMES = np.arange(4)
STEPS = (8,32,128,384)
PENALTIES = (0.,5.,20.,80.)
PERMS = list(itertools.permutations(range(3)))


def normal(z):
    return z / np.linalg.norm(z, axis=1, keepdims=True)


def make_probes(seed, n):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n,3)) + 1j*rng.normal(size=(n,3))
    z[:n//2] = NOM[np.arange(n//2)%3] + .35*z[:n//2]
    return normal(z)


TRAIN=make_probes(409,96)
TEST=make_probes(607,48)
triples=list(itertools.product(range(3),repeat=3))
labels=sorted({tuple(np.bincount(x,minlength=3)) for x in triples})
EXP=np.array(labels)
embedding=np.zeros((27,len(labels)))
for row,t in enumerate(triples):
    j=labels.index(tuple(np.bincount(t,minlength=3)))
    embedding[row,j]=1
MULT=np.sqrt(embedding.sum(0))
embedding/=MULT


def sym3(z):
    return MULT*np.prod(z[:,None,:]**EXP,axis=2)


def tomography_decoder():
    h=[]
    for j in range(10):
        m=np.zeros((10,10),complex);m[j,j]=1;h.append(m)
        for k in range(j):
            m=np.zeros((10,10),complex);m[j,k]=m[k,j]=1/np.sqrt(2);h.append(m)
            m=np.zeros((10,10),complex);m[j,k]=1j/np.sqrt(2);m[k,j]=-m[j,k];h.append(m)
    h=np.array(h)
    effects=[]
    for v in TRAIN:
        P=np.outer(v,v.conj()); N=np.eye(3)-P
        for k in OUTCOMES:
            terms=[P]*k+[N]*(3-k)
            e=math.comb(3,k)*np.kron(np.kron(terms[0],terms[1]),terms[2])
            effects.append(embedding.T @ e @ embedding)
    design=np.einsum("aij,bji->ab",np.array(effects),h).real
    assert np.linalg.matrix_rank(design)==100
    return np.linalg.pinv(design,rcond=1e-10),h


def probabilities(f):
    return np.stack([(1-f)**3,3*f*(1-f)**2,3*f**2*(1-f),f**3],axis=-1)


def histogram(probes,states):
    return probabilities(np.clip(abs(probes.conj()@states.T)**2,0,1)).mean(1)


def observe(seed):
    rng=np.random.default_rng(seed)
    angle=rng.uniform(-.21,.21)+rng.uniform(-.15,.15,3)+2*np.pi*np.arange(3)/3
    polar=np.pi/4+rng.uniform(-.13,.13,3)
    leak=rng.uniform(.08,.27,3)*np.exp(1j*rng.uniform(-np.pi,np.pi,3))
    states=normal(np.c_[np.cos(polar),np.sin(polar)*np.exp(1j*angle),leak])
    counts=np.array([rng.multinomial(SHOTS,p) for p in histogram(TRAIN,states)])
    return states,counts


def tangent(z,g):
    return g - z*np.sum(z.conj()*g,axis=1,keepdims=True)


def field_fits(target,method):
    z=NOM.copy()
    fits=[]
    for step in range(1,max(STEPS)+1):
        t=sym3(z); model=t.T@t.conj()/len(t)
        derivatives=[]
        for i in range(3):
            power=EXP.copy()
            power[:,i]=np.maximum(power[:,i]-1,0)
            derivatives.append(MULT*EXP[:,i]*np.prod(z[:,None,:]**power,axis=2))
        jac=np.stack(derivatives,axis=-1)
        def terms(m):
            mt=t@m.T
            mass=.05+.95*np.sum(t.conj()*mt,axis=1).real
            slope=tangent(z,.95*np.einsum("njk,nj->nk",jac.conj(),mt))
            return mass[:,None],slope
        hp,gp=terms(target);hq,gq=terms(model)
        v=gp/hp-gq/hq
        if method=="matched_mmd":
            raw=gp-gq
            v=raw*(np.linalg.norm(v,axis=1)/np.maximum(np.linalg.norm(raw,axis=1),1e-12))[:,None]
        z=normal(z+.13*v)
        if step in STEPS: fits.append(z.copy())
    return fits


def mle(counts):
    fits=[]
    def unpack(x):
        return x[:9].reshape(3,3)+1j*x[9:].reshape(3,3)
    for penalty in PENALTIES:
        def objective(x):
            raw=unpack(x);z=normal(raw)
            overlaps=TRAIN.conj()@z.T
            f=np.clip(abs(overlaps)**2,0,1)
            pr=np.maximum(probabilities(f).mean(1),1e-12)
            slopes=np.stack([-3*(1-f)**2,3*(1-f)*(1-3*f),3*f*(2-3*f),3*f**2],axis=-1)
            df=-np.einsum("nb,njb->nj",counts/pr,slopes)/3
            corr=np.sum(NOM.conj()*z,axis=1)
            value=-np.sum(counts*np.log(pr))+penalty*np.sum(1-abs(corr)**2)
            grad=2*tangent(z,(df*overlaps).T@TRAIN-penalty*corr[:,None]*NOM)
            grad/=np.linalg.norm(raw,axis=1,keepdims=True)
            return value,np.r_[grad.real.ravel(),grad.imag.ravel()]
        result=minimize(objective,np.r_[NOM.real.ravel(),NOM.imag.ravel()],jac=True,
                        method="L-BFGS-B",options={"maxiter":192,"ftol":1e-11})
        if not result.success: raise ValueError(result.message)
        fits.append(normal(unpack(result.x)))
    return fits


def score(estimate,truth):
    rmse=np.sqrt(np.mean((histogram(TEST,estimate)-histogram(TEST,truth))**2))
    fid=abs(estimate.conj()@truth.T)**2
    infid=1-max(fid[np.arange(3),list(p)].mean() for p in PERMS)
    return [float(rmse),float(infid)]


def run():
    decoder,h=tomography_decoder()
    rows=[]
    start=time.monotonic()
    print("qutrit screening 0/18",file=sys.stderr,flush=True)
    for split,seeds in (("tune",range(24100,24106)),("screen",range(24300,24312))):
        for seed in seeds:
            truth,counts=observe(seed)
            linear=np.tensordot(decoder@(counts.ravel()/SHOTS),h,axes=1)
            ev,vec=np.linalg.eigh(linear)
            ev=ev.clip(0)
            target=(vec*(ev/ev.sum()))@vec.conj().T
            arms={m:field_fits(target,m) for m in ("drift","matched_mmd")}
            arms["direct_likelihood"]=mle(counts)
            arms["frozen"]=[NOM]
            rows.append({"split":split,"seed":seed,"scores":{m:[score(x,truth) for x in fit] for m,fit in arms.items()}})
            if sys.stderr.isatty():
                elapsed=time.monotonic()-start
                print(f"{split} {len(rows)}/18 {elapsed:.1f}s ETA {elapsed*(18-len(rows))/len(rows):.1f}s".ljust(68),
                      end="\r",file=sys.stderr,flush=True)
    best={m:int(np.mean([r["scores"][m] for r in rows if r["split"]=="tune"],0)[:,0].argmin())
          for m in rows[0]["scores"]}
    values={m:np.array([r["scores"][m][idx] for r in rows if r["split"]=="screen"]) for m,idx in best.items()}
    summary={m:{"mean_heldout_probability_rmse":float(v[:,0].mean()),"mean_infid":float(v[:,1].mean()),
                "drift_lower_rmse":int(np.sum(values["drift"][:,0]<v[:,0]))} for m,v in values.items()}
    print(f"completed 18/18 in {time.monotonic()-start:.1f}s",file=sys.stderr)
    return {"target_kernel":"0.05+0.95F^3", "stopping_steps":STEPS,"mle_penalties":PENALTIES,
            "copies_per_instance":3*len(TRAIN)*SHOTS,"selected_index":best,"summary":summary,"rows":rows}
if __name__=="__main__":
    with threadpool_limits(limits=1):
        print(json.dumps(run(),indent=2,allow_nan=False))
