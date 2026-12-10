"""Replay identical measured histories and isolate target quality from training loss."""
from dataclasses import asdict
from functools import lru_cache
import time

import numpy as np
from scipy.linalg import expm
from scipy.stats import wasserstein_distance
import torch

from guarded_ar import TEMPERATURES
from models import inner, overlap, product
from scale_study import attraction, moments, pauli_actions
from unravel_fit import Circuit, rng
from unravel_source import (COUPLINGS, Condition, MAX_HISTORY, MAX_TIME, codes,
                            entropy, estimate_states, events, kraus, layers, one_qubit, product_kets,
                            readout, second, trajectories)


ARMS = ("ar_rec","ar_true","fidelity_rec","fidelity_true","mmd_rec","mmd_true","born")
BUCKETS = ((1,1,"1"),(2,4,"2-4"),(5,2**30,"5+"))


@lru_cache(maxsize=32)
def xy_layers(n,seed,u,v):
    """Disordered anisotropic XY chain with local Z rotations, parity preserving."""
    gen=rng(seed,519,n)
    fields=gen.uniform(-.6,.6,n)
    bonds=gen.uniform(.8,1.2,n-1)
    result=[]
    for j in range(MAX_TIME):
        gates=[(i,1,one_qubit(0.,fields[i]+.35*v*(-1)**i).astype(np.complex64)) for i in range(n)]
        for i in range(j%2,n-1,2):
            g=bonds[i]*((.65+.15*u)*COUPLINGS[0]+(.25-.12*u)*COUPLINGS[1])
            gates.append((i,2,expm(-1j*g).astype(np.complex64)))
        result.append(gates)
    return result


def propagate(n,family,seed,c,num,gen=None,history=None):
    if history is None and family!="xy":
        return trajectories(n,family,seed,c,num,gen)
    gates=xy_layers(n,seed,c.u,c.v) if family=="xy" else layers(n,family,seed,c.u,c.v)
    x=np.zeros((num,2**n),np.complex64)
    x[:,int("01"*(n//2),2)]=1
    logs=np.zeros((num,MAX_HISTORY),np.int8) if history is None else history
    diag=kraus(c.angle)
    for j,ops in enumerate(gates[:c.time]):
        for i,w,g in ops:
            view=x.reshape(num,-1,2**w,2**(n-i-w))
            x=np.einsum("kl,balt->bakt",g,view).reshape(num,-1)
        for k in range(events(n,j),events(n,j+1)):
            site=(n//2-1+k)%n
            bit=(np.arange(2**n)>>(n-1-site))&1
            if history is None:
                pop=np.stack([np.sum(np.abs(x[:,bit==v])**2,axis=1) for v in (0,1)],axis=1)
                prob=pop@(diag**2).T
                logs[:,k]=gen.random(num)<prob[:,1]/prob.sum(1)
            x*=diag[logs[:,k,None],bit[None,:]]
            norm=np.linalg.norm(x,axis=1,keepdims=True)
            if np.any(norm<1e-10):
                raise ValueError("An archived history has zero Born probability")
            x/=norm
    return x,logs


def measured(n,family,seed,c,i,total):
    gen=rng(seed,668,i)
    rows=[]
    for j in range(0,total,128):
        x,h=propagate(n,family,seed,c,min(total-j,128),gen)
        a,o=readout(x,n,gen)
        rows.append((h,a,o))
    return tuple(np.concatenate(parts) for parts in zip(*rows))


def targets(n,family,seed,c,raw,budget):
    h,a,o=(arr[:budget] for arr in raw)
    ids,first,inv,counts=np.unique(codes(h),return_index=True,return_inverse=True,return_counts=True)
    true=np.concatenate([propagate(n,family,seed,c,len(ix),history=h[ix])[0]
                         for ix in np.array_split(first,(len(first)+63)//64)])
    rec,actual_inv,actual_counts=estimate_states(product_kets(a,o),codes(h))
    if not (np.array_equal(inv,actual_inv) and np.array_equal(counts,actual_counts)):
        raise AssertionError("Target histories do not match")
    true_s,rec_s=entropy(true,n),entropy(rec,n)
    fidelity=np.abs(np.sum(true.conj()*rec,axis=1))**2
    if np.any(rec_s[counts==1]>2e-5):
        raise AssertionError("A singleton local Pauli estimate must be a product state")
    audit=[]
    for mask,label in [(np.ones(len(ids),bool),"all")]+[
            ((counts>=lo)&(counts<=hi),label) for lo,hi,label in BUCKETS]:
        if mask.any():
            w=counts[mask]
            s=true_s[mask]; r=rec_s[mask]
            audit.append(dict(bucket=label,histories=len(w),shots=int(w.sum()),mass=w.sum()/budget,
                        true_entropy=float(np.average(s,weights=w)),rec_entropy=float(np.average(r,weights=w)),
                        signed_bias=float(np.average(r-s,weights=w)),
                        paired_mae=float(np.average(np.abs(r-s),weights=w)),
                        entropy_w1=wasserstein_distance(r,s,w,w),fidelity=float(np.average(fidelity[mask],weights=w)),
                        history_equal_bias=float(np.mean(r-s))))
    features=[float(counts[counts==1].sum()/budget),float(np.average(rec_s,weights=counts))]
    return dict(hist=torch.from_numpy(h),axes=a,out=o,inv=inv,true=torch.from_numpy(true),
                rec=torch.from_numpy(rec),features=features),audit


def assessment_conditions(seed,stage,quick):
    # Validation and confirmation controls are different from training and from one another.
    gen=rng(seed,832 if stage=="dev" else 833)
    angles=(0.,.25,.5,1.) if stage=="dev" else (0.,.125,.375,.5,.625,.875,1.)
    times=(6,9) if stage=="dev" else (6,7,12)
    if quick:
        times=(times[-1],)
    return [Condition(*map(float,p),t,a,i) for i,p in enumerate(gen.uniform(-1,1,(1 if quick else 3,2)))
            for t in times for a in angles]


def scores(x,n):
    # Second cut is at a different physical bond; also score projective state similarity separately.
    cut=n//2-1
    p=np.linalg.svd(x.reshape(-1,2**cut,2**(n-cut)),compute_uv=False)
    alt=-np.log2(np.sum(p**4,axis=1).clip(2.**-cut,1))
    return entropy(x,n),alt,second(x,n)


def fidelity_energy(x,y):
    def chord(a,b):
        return np.sqrt(np.maximum(0.,1-np.abs(a@b.conj().T)**2))
    def within(a):
        z=chord(a,a)
        return (z.sum()-np.trace(z))/(len(a)*(len(a)-1))
    return float(2*chord(x,y).mean()-within(x)-within(y))


def references(n,family,seed,cs,count):
    refs=[]
    for i,c in enumerate(cs):
        x,_=propagate(n,family,seed,c,count,rng(seed,926,i))
        y,_=propagate(n,family,seed,c,count,rng(seed,927,i))
        s,alt,m=scores(x,n)
        refs.append((s,alt,m,x,wasserstein_distance(s,entropy(y,n))))
    return refs


def predictions_input(n,c,cs,data):
    # Interpolate record-only covariates. No measurement from a test control is used.
    dist=np.array([((z.u-c.u)**2+(z.v-c.v)**2)/2+(z.time-c.time)**2/9+
                   12*(z.angle-c.angle)**2 for z in cs])
    w=np.exp(-dist+dist.min())
    feat=np.average([v["features"] for v in data],axis=0,weights=w)
    return [float(c.angle),float(c.angle**2),float(n/10),float(c.time/12),*map(float,feat)]


def marginal_mmd(x,y,actions):
    # Match the feature geometry, running batch scale and temperatures of attraction().
    # The bandwidth is adaptive, so the U-form is not an unbiased fixed-kernel statistic.
    states=torch.cat([y,x])
    m=moments(states,actions)
    gram=overlap(states,states)+.15*product(m,m)
    diagonal=gram.diagonal()
    square=diagonal[:,None]+diagonal[None,:]-2*gram
    mask=(square>0)&~torch.eye(len(states),device=x.device,dtype=torch.bool)
    distance=torch.where(mask,square.clamp_min(1e-16).sqrt(),0.)
    b=len(y)
    scale=distance[b:].detach().mean().clamp_min(1e-6)
    k=sum(torch.exp(-distance/(scale*t)) for t in TEMPERATURES)/len(TEMPERATURES)
    def offdiag(a):
        return (a.sum()-a.diagonal().sum())/(len(a)*(len(a)-1))
    return offdiag(k[:b,:b])+offdiag(k[b:,b:])-2*k[b:,:b].mean()


def evaluate(model,n,cs,bank,refs,seed,count):
    rows=[]
    with torch.no_grad():
        for i,(c,(s,alt,m,x,floor)) in enumerate(zip(cs,refs,strict=True)):
            h=bank.sample(c,count,rng(seed,934,i))
            y=np.concatenate([model(c,torch.from_numpy(a)).numpy() for a in np.array_split(h,(count+31)//32)])
            sy,ay,my=scores(y,n)
            rows.append(dict(**asdict(c),entropy=wasserstein_distance(s,sy),alt=wasserstein_distance(alt,ay),
                             moments=float(np.mean((m-my)**2)**.5),state_energy=fidelity_energy(y,x),
                             signed_entropy=float(sy.mean()-s.mean()),zero=float(s.mean()),noise_floor=floor))
    return rows


def simple_controls(n,cs,data,eval_cs,refs,seed,count):
    output={"nearest":[],"product":[]}
    product=np.zeros((count,2**n),np.complex64)
    product[:,int("01"*(n//2),2)]=1
    for i,(c,(s,alt,m,x,floor)) in enumerate(zip(eval_cs,refs,strict=True)):
        j=min(range(len(cs)),key=lambda k:(abs(cs[k].angle-c.angle),abs(cs[k].time-c.time),
                                           (cs[k].u-c.u)**2+(cs[k].v-c.v)**2))
        draw=rng(seed,934,i).integers(len(data[j]["inv"]),size=count)
        for name,y in (("product",product),("nearest",data[j]["rec"][data[j]["inv"][draw]].numpy())):
            sy,ay,my=scores(y,n)
            output[name].append(dict(**asdict(c),entropy=wasserstein_distance(s,sy),
                alt=wasserstein_distance(alt,ay),moments=float(np.mean((m-my)**2)**.5),
                state_energy=fidelity_energy(y,x),signed_entropy=float(sy.mean()-s.mean()),
                zero=float(s.mean()),noise_floor=floor))
    return output


def train(n,seed,cs,data,bank,eval_cs,refs,arm,depth,rate,stops,count,notify):
    torch.manual_seed(seed+974)
    model=Circuit(n,depth)
    optimizer=torch.optim.Adam(model.parameters(),lr=rate)
    stream=rng(seed,975)
    target_stream=rng(seed,976)
    actions=pauli_actions(n)
    method,_,source=arm.partition("_")
    result={}; fit_seconds=0.
    for i in range(1,max(stops)+1):
        if i%32==1:
            notify(i-1)
        begin=time.perf_counter()
        j=stream.integers(len(cs))
        item=data[j]
        ix=stream.integers(len(item["hist"]),size=16)
        x=model(cs[j],item["hist"][ix])
        if method=="born":
            v=torch.from_numpy(product_kets(item["axes"][ix],item["out"][ix]))
            loss=-(inner(v,x).abs().square()+1e-8).log().mean()
        else:
            ids=ix if method=="fidelity" else target_stream.integers(len(item["hist"]),size=len(ix))
            target=item[source][item["inv"][ids]]
            if method=="fidelity":
                loss=(1-inner(x,target).abs().square()).mean()
            elif method=="ar":
                loss=attraction(x,target,actions,TEMPERATURES)
            elif method=="mmd":
                loss=marginal_mmd(x,target,actions)
            else:
                raise ValueError(arm)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
        optimizer.step()
        fit_seconds+=time.perf_counter()-begin
        if i in stops:
            result[str(i)]=dict(seconds=fit_seconds,rows=evaluate(model,n,eval_cs,bank,refs,seed,count))
    return result
