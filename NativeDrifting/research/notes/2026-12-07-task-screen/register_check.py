"""One physical register update, same sources as the independent readout qutrit screen.
Uses ideal mean channels on fresh accepted anchors. No fitted multi-step generator.
"""
import json
import sys
import numpy as np
from leakage_screen import NOM, observe

ETA = (0.,.005,.01,.025,.05,.10)
LAMBDA = 2.
def outer(z):
    return z[:,:,None]*z[:,None,:].conj()
def comm(a,b):
    return a@b-b@a
def collision(r,s,t):
    c=np.cos(t);v=np.sin(t)
    return c*c*r+v*v*s-1j*c*v*comm(s,r)
def run_case(truth):
    target, model = outer(truth),outer(NOM)
    scores={m:np.zeros(len(ETA)) for m in ("drift","matched_mmd","attraction","paired_oracle")}
    source_costs=[]
    for i,x in enumerate(model):
        def tilt(lib):
            weights=np.exp(LAMBDA*(np.einsum("ij,nji->n",x,lib).real-1))
            return np.average(lib,axis=0,weights=weights),weights.mean()
        tp,hp=tilt(target);tq,hq=tilt(model)
        native=comm(x,comm(x,tp-tq))
        alt=comm(x,comm(x,hp*tp-hq*tq))
        mult=np.linalg.norm(native)/max(1e-14,np.linalg.norm(alt))
        source_costs.append(2*(1+LAMBDA/hp))
        for m,sc in scores.items():
            if m=="drift": terms=((tp,1.),(tq,-1.))
            elif m=="matched_mmd": terms=((tp,hp*mult),(tq,-hq*mult))
            elif m=="attraction": terms=((tp,1.),)
            else: terms=((target[i],1.),)
            for j,eta in enumerate(ETA):
                rho=x.copy()
                for tau,side in terms:
                    for phase in (-1,1):
                        gate=np.eye(3)+(1j*phase-1)*x
                        rho=collision(rho,gate@tau@gate.conj().T,-phase*side*eta*LAMBDA/2)
                assert abs(np.trace(rho)-1)<1e-10 and np.linalg.eigvalsh(rho)[0]>-1e-10
                sc[j]+=(1-np.trace(rho@target[i]).real)/3
    return {k:v.tolist() for k,v in scores.items()},float(np.mean(source_costs))
def run():
    rows=[]
    for split,seeds in (("tune",range(24100,24106)),("screen",range(24300,24312))):
        for seed in seeds:
            truth,_=observe(seed)
            sc,cost=run_case(truth)
            rows.append(dict(split=split,seed=seed,infid=sc,expected_target_copies_per_output=cost))
    best={k:int(np.mean([r["infid"][k] for r in rows if r["split"]=="tune"],0).argmin()) for k in rows[0]["infid"]}
    hold=[r for r in rows if r["split"]=="screen"]
    vals={m:np.array([r["infid"][m][i] for r in hold]) for m,i in best.items()}
    summary={k:{"eta":ETA[best[k]], "mean_one_step_infid":float(v.mean()),
                "drift_lower":int(sum(vals["drift"]<v))} for k,v in vals.items()}
    return dict(etas=ETA,summary=summary,initial=float(np.mean([r["infid"]["drift"][0] for r in hold])),
                expected_target_copies_per_native_output=float(np.mean([r["expected_target_copies_per_output"] for r in hold])),rows=rows)
if __name__=="__main__":
    print(json.dumps(run(),indent=2,allow_nan=False))
