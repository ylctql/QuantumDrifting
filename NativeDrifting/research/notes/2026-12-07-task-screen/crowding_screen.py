"""Mechanism check on two nearby reference modes. Exploratory follow-up to trine screen."""
import json
import sys
import time

import numpy as np
from scipy.linalg import expm
from register_check import collision, comm, outer

ETAS=(0.,.005,.015,.04,.10,.20)
BW=2.
METHODS=("native","attraction","native_unitary_ref","mmd_unitary_ref","paired_oracle")
def source(seed,change):
    rng=np.random.default_rng(seed)
    gap=rng.uniform(.80,1.40)
    angles=np.array([-gap/2,gap/2,np.pi])
    widening=change*rng.uniform(.26,.43)
    target=angles+widening*np.array([-.5,.5,0])+rng.normal(0,.035,3)
    leak=rng.uniform(.03,.11,3)*np.exp(1j*rng.uniform(-np.pi,np.pi,3))
    nom=np.c_[np.ones(3),np.exp(1j*angles),np.zeros(3)]/np.sqrt(2)
    truth=np.c_[np.ones(3)/np.sqrt(2),np.exp(1j*target)/np.sqrt(2),leak]
    truth/=np.linalg.norm(truth,axis=1,keepdims=True)
    return outer(nom),outer(truth)

def case(seed,change):
    q,p=source(seed,change);scores={m:np.zeros(len(ETAS)) for m in METHODS}
    margin=0.
    for i,x in enumerate(q):
        def conditioned(lib):
            weights=np.exp(BW*(np.einsum("ij,nji->n",x,lib).real-1))
            return np.average(lib,axis=0,weights=weights),weights.mean()
        tp,hp=conditioned(p);tq,hq=conditioned(q)
        tangent=lambda a:comm(x,comm(x,a))
        margin-=BW*np.trace(p[i]@tangent(tq)).real/3
        scale=np.linalg.norm(tangent(tp-tq))/max(np.linalg.norm(tangent(hp*tp-hq*tq)),1e-12)
        for m in METHODS:
            pos,ap,neg,aq=tp,1.,tq,1.
            if m=="paired_oracle":pos=p[i]
            if m=="mmd_unitary_ref":ap=hp*scale;aq=hq*scale
            for k,eta in enumerate(ETAS):
                rho=x.copy()
                sides=[(pos,ap)]
                if m=="native":sides.append((neg,-aq))
                for anchor,side in sides:
                    for phase in (-1,1):
                        rot=np.eye(3)+(phase*1j-1)*x
                        rho=collision(rho,rot@anchor@rot.conj().T,-phase*side*eta*BW/2)
                if m.endswith("_unitary_ref"):
                    gate=expm(-eta*BW*aq*comm(neg,x))
                    rho=gate@rho@gate.conj().T
                assert abs(np.trace(rho)-1)<1e-10 and np.linalg.eigvalsh(rho)[0]>-1e-10
                scores[m][k]+=(1-np.trace(rho@p[i]).real)/3
    return {k:v.tolist() for k,v in scores.items()},float(margin)

def run():
    rows=[];start=time.monotonic()
    print("checking geometries 0/48",file=sys.stderr,flush=True)
    for split,seeds in (("tune",range(32000,32008)),("screen",range(32500,32516))):
        for seed in seeds:
            for direction in (-1,1):
                scores,margin=case(seed,direction)
                rows.append({"seed":seed,"split":split,"gap_change":direction,"margin":margin,"infid":scores})
            n=len(rows);e=time.monotonic()-start
            if sys.stderr.isatty():print(f"{n}/48 {e:.1f}s ETA {e*(48-n)/n:.1f}s".ljust(60),end="\r",file=sys.stderr)
    best={m:int(np.mean([r["infid"][m] for r in rows if r["split"]=="tune"],0).argmin()) for m in METHODS}
    summary={}
    for direction in (-1,1):
        subset=[r for r in rows if r["split"]=="screen" and r["gap_change"]==direction]
        scores={m:np.array([r["infid"][m][i] for r in subset]) for m,i in best.items()}
        summary[str(direction)]={"means":{m:float(v.mean()) for m,v in scores.items()},
                            "margin":float(np.mean([r["margin"] for r in subset])),
                            "initial":float(np.mean([r["infid"]["native"][0] for r in subset])),
                            "native_unitary_ref_lower":{m:int(sum(scores["native_unitary_ref"]<v)) for m,v in scores.items()}}
    print(f"completed 48/48 in {time.monotonic()-start:.1f}s",file=sys.stderr)
    return {"etas":ETAS,"selected_eta":{m:ETAS[i] for m,i in best.items()},"summary":summary,"rows":rows}
if __name__=="__main__":
    print(json.dumps(run(),indent=2,allow_nan=False))
