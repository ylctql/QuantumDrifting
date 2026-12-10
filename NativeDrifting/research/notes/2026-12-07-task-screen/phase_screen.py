"""Blind trine-source calibration: information audit and paired finite-shot development screen.

python -B -X utf8 phase_screen.py > phase_screen_results.json
Only NumPy and SciPy are needed. The truth is used exclusively to generate data and score fits.
"""
from itertools import permutations
from math import comb, pi
import json
import time
import sys

import numpy as np
from scipy.optimize import minimize


K = 3
BASE = np.arange(K) * 2*pi/K
H = np.arange(1,4)
SHOTS = 192
STOP = (16,64,256,1024)
WEIGHTS = {"overlap_cubed":np.array([15,6,1])/32, "harmonics":np.ones(3)/12}
CONST = {"overlap_cubed":10/32,"harmonics":.75}
PENALTIES = (0.,2.,8.,32.,128.)
PERMS = list(permutations(range(3)))


def density(k, r, angle):
    j=np.arange(r+1)
    diff=j[:,None]-j
    sums=np.array([comb(r,int(i)) for i in j])
    return np.sqrt(sums[:,None]*sums)*np.exp(1j*diff*angle)*(diff%k==0)/2**r


def collective(k,r):
    rho=density(k,r,.172)
    j=np.arange(r+1)
    derivative=1j*(j[:,None]-j)*rho
    eig,basis=np.linalg.eigh(rho)
    numerator=np.abs(basis.conj().T@derivative@basis)**2
    denom=eig[:,None]+eig
    keep=denom>1e-12
    return float(np.sum(2*numerator[keep]/denom[keep]))


def local_information(res):
    # First two adaptive equatorial measurements can have 2, 3 or 4 regular-polygon effects.
    # Last measurement optimized analytically via conditional qubit QFI.
    vec=np.c_[np.cos(BASE),np.sin(BASE)]
    derivative=np.c_[-np.sin(BASE),np.cos(BASE)]
    actions=[]
    for sides in (2,3,4):
        for t in range(res):
            angles=2*pi*((t+.1537)/res+np.arange(sides))/sides
            dirs=np.c_[np.cos(angles),np.sin(angles)]
            actions.append(((1+dirs@vec.T)/sides,dirs@derivative.T/sides))
    ap=np.concatenate([x[0] for x in actions]); ad=np.concatenate([x[1] for x in actions])
    offsets=np.cumsum([0]+[len(pr) for pr,_ in actions])[:-1]
    best=0.
    for prob,dprob in actions:
        info=0.
        for w0,d0 in zip(prob/3,dprob/3):
            w=ap*w0; dw=ad*w0+ap*d0
            p=w.sum(1)[:,None]; dp=dw.sum(1)[:,None]
            r=(w@vec)/p
            dr=(dw@vec+w@derivative-dp*r)/p
            residual=1-(r*r).sum(1)
            leaf=p[:,0]*((dr*dr).sum(1)+(dr*r).sum(1)**2/np.maximum(1e-15,residual))+dp[:,0]**2/p[:,0]
            info+=float(np.add.reduceat(leaf,offsets).max())
        best=max(best,info)
    return best


def obs(seed):
    rng=np.random.default_rng(seed)
    shape=rng.uniform(-.20,.20,3)
    truth=BASE+rng.uniform(-.20,.20)+shape-shape.mean()
    mom=np.exp(1j*truth[:,None]*H).mean(0)
    means=np.stack([mom.real,mom.imag])
    keep=rng.binomial(SHOTS,np.broadcast_to(2.**(1-H),means.shape))
    pos=rng.binomial(keep,np.clip((1+means)/2,0,1))
    return truth,keep,pos


def score(phases,truth):
    # Physical Born infidelity with optimal relabeling; truth never supplied during fitting.
    infid=min(float(np.mean(np.sin((phases-truth[list(p)])/2)**2)) for p in PERMS)
    hz=np.arange(4,7)
    gap=np.exp(1j*phases[:,None]*hz).mean(0)-np.exp(1j*truth[:,None]*hz).mean(0)
    rprob=float(np.sqrt(np.mean(np.r_[gap.real,gap.imag]**2))/2)
    return [infid,rprob]


def fields(keep,pos,method):
    observed=2*pos/np.maximum(keep,1)-1
    target=observed[0]+1j*observed[1]
    fits=[]
    for label,weights in WEIGHTS.items():
        x=BASE.copy()
        for step in range(1,max(STOP)+1):
            z=np.exp(1j*x[:,None]*H)
            yp=z.conj()*target
            yq=z.conj()*z.mean(0)
            hp=CONST[label]+yp.real@weights; hq=CONST[label]+yq.real@weights
            if hp.min()<=0: raise ValueError("Nonpositive estimated kernel mean")
            gp=yp.imag@(H*weights);gq=yq.imag@(H*weights)
            v=gp/hp-gq/hq
            if method=="matched_mmd":
                v=np.sign(gp-gq)*abs(v)
            x+=.14*v
            if step in STOP: fits.append(x.copy())
    return fits


def direct_fit(keep,pos):
    fits=[]
    for penalty in PENALTIES:
        def value(x):
            z=np.exp(1j*x[:,None]*H)
            moment=z.mean(0)
            mean=np.clip(np.stack([moment.real,moment.imag]),-1+1e-10,1-1e-10)
            cost=-np.sum(pos*np.log((1+mean)/2)+(keep-pos)*np.log((1-mean)/2))
            d=(keep*mean-(2*pos-keep))/(1-mean**2)
            grad=(-z.imag*H@d[0]+z.real*H@d[1])/len(x)
            offset=x-BASE;shape=offset-offset.mean()
            return cost+.5*penalty*(shape@shape),grad+penalty*shape
        fits.append(minimize(value,BASE.copy(),method="L-BFGS-B",jac=True,
                             bounds=[(a-.65,a+.65) for a in BASE],
                             options={"ftol":1e-12}).x)
    return fits


def run():
    rows=[]
    start=time.monotonic()
    print("calibration 0/32", file=sys.stderr, flush=True)
    for split,seeds in (("tune",range(13300,13308)),("screen",range(13500,13524))):
        for seed in seeds:
            if sys.stderr.isatty() and rows:
                elapsed=time.monotonic()-start
                print(f"{split} {len(rows)}/32 {elapsed:.1f}s ETA {elapsed*(32-len(rows))/len(rows):.1f}s".ljust(70), end="\r", file=sys.stderr, flush=True)
            truth,keep,pos=obs(seed)
            arms={m:fields(keep,pos,m) for m in ("drift","matched_mmd")}
            arms["direct_likelihood"]=direct_fit(keep,pos)
            arms["frozen"]=[BASE]
            rows.append({"split":split,"seed":seed,"accepted":int(keep.sum()),"scores":{
                m:[score(x,truth) for x in fits] for m,fits in arms.items()}})
    best={m:int(np.mean([r["scores"][m] for r in rows if r["split"]=="tune"],0)[:,0].argmin())
          for m in rows[0]["scores"]}
    values={m:np.array([r["scores"][m][idx] for r in rows if r["split"]=="screen"]) for m,idx in best.items()}
    summary={m:{"mean_infid":float(v[:,0].mean()),"mean_heldout_probability_rmse":float(v[:,1].mean()),
                "drift_lower_infid":int(np.sum(values["drift"][:,0]<v[:,0]))} for m,v in values.items()}
    print(f"calibration 32/32 {time.monotonic()-start:.1f}s; checking Fisher information",file=sys.stderr, flush=True)
    qfi=[collective(3,r) for r in (1,2,3)]
    np.testing.assert_allclose(qfi,[0,0,2.25],atol=1e-12)
    return {"rigid":{"qfi_by_copies":qfi,"adaptive_local_24":local_information(24),
                     "adaptive_local_120":local_information(120)},
            "nonrigid":{"shots_per_quadrature_and_r":SHOTS, "copies_per_instance":2*SHOTS*sum(range(1,4)),
                        "selection":"mean tune infidelity", "selected_index":best, "summary":summary,"rows":rows}}
if __name__=="__main__":
    print(json.dumps(run(),indent=2,allow_nan=False))
