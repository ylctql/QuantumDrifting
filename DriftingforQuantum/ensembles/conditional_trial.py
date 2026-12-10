"""Independent physical readouts and matched objectives for the trajectory study."""
from dataclasses import asdict
from functools import lru_cache

import numpy as np
import torch
from scipy.stats import wasserstein_distance

from guarded_ar import TEMPERATURES
from models import inner, overlap, product
from scale_study import attraction, moments
from trajectory_mechanism import fidelity_energy, marginal_mmd, propagate
from unravel_fit import rng
from unravel_source import (Condition, MAX_HISTORY, MAX_TIME, codes, entropy, events,
                           kraus, one_qubit, product_kets, readout)


@lru_cache(maxsize=64)
def facilitated_layers(n,seed,u,v):
    """Kinetically constrained drives: the left site controls a rotation on the right."""
    g=rng(seed,3501,n)
    shifts=g.uniform(-.4,.4,n)
    bonds=g.uniform(.85,1.15,n-1)
    layers=[]
    for t in range(MAX_TIME):
        ops=[(i,one_qubit(.65+.3*u,shifts[i]+.4*v*(-1)**i)) for i in range(n)]
        for i in range(t%2,n-1,2):
            cx=np.eye(4,dtype=complex)
            cx[2:,2:]=one_qubit((1.5+.4*v)*bonds[i],.3*u)
            ops.append((i,cx))
        layers.append([(i,g.astype(np.complex64)) for i,g in ops])
    return layers


def source(n,family,seed,c,count,gen,history=None):
    if family!="facilitated":
        return propagate(n,family,seed,c,count,gen,history)
    x=np.zeros((count,2**n),np.complex64)
    x[:,int("01"*(n//2),2)]=1
    h=np.zeros((count,MAX_HISTORY),np.int8) if history is None else history
    diagonal=kraus(c.angle)
    for t,ops in enumerate(facilitated_layers(n,seed,c.u,c.v)[:c.time]):
        for site,g in ops:
            d=len(g)
            view=x.reshape(count,2**site,d,-1)
            x=np.einsum("ij,bajk->baik",g,view).reshape(count,-1)
        for k in range(events(n,t),events(n,t+1)):
            site=(n//2-1+k)%n
            bit=(np.arange(2**n)>>(n-1-site))&1
            if history is None:
                mass=(abs(x)**2)@(diagonal[1,bit]**2)
                h[:,k]=gen.random(count)<(mass/(abs(x)**2).sum(1)).clip(0,1)
            x*=diagonal[h[:,k,None],bit]
            x/=np.linalg.norm(x,axis=1,keepdims=True)
    return x,h


def test_conditions(seed,pilot):
    params=rng(seed,3502).uniform(-1,1,(1 if pilot else 2,2))
    return [Condition(float(u),float(v),t,a,i) for i,(u,v) in enumerate(params)
            for t in ((9,) if pilot else (6,7,12)) for a in (0.,.5,1.)]


def independent_records(n,family,seed,cs,count):
    records=[]
    for i,c in enumerate(cs):
        x,h=source(n,family,seed,c,count,rng(seed,3503,i))
        a,o=readout(x,n,rng(seed,3504,i))
        ref,_=source(n,family,seed,c,count,rng(seed,3505,i))
        gen=rng(seed,3506,i)
        order=gen.permutation(count)
        perms=[np.roll(order,s)[np.argsort(order)] for s in gen.choice(np.arange(1,count),4,replace=False)]
        ket=product_kets(a,o)
        prob=abs((ket.conj()*x).sum(1))**2
        records.append(dict(h=h,ket=ket,ref=ref,truth=x,entropy=entropy(ref,n),
                            perms=perms,oracle=logscore(prob,n)))
    return records


def logscore(p,n):
    # Every issued distribution uses the same normalized uniform mixture.
    return float(-np.log2(.999*p+.001*2.**-n).mean())


def outputs(model,c,h):
    return np.concatenate([model(c,torch.from_numpy(h[i:i+32])).numpy() for i in range(0,len(h),32)])


@torch.no_grad()
def evaluate(model,n,seed,cs,records,bank):
    rows=[]
    for i,(c,r) in enumerate(zip(cs,records,strict=True)):
        h=r["h"]
        y=outputs(model,c,h)
        free=outputs(model,c,bank.sample(c,len(h),rng(seed,3507,i)))
        # One row per held-out shot; all columns predict the same observed readout.
        p=abs(r["ket"].conj()@y.T)**2
        aligned=logscore(p.diagonal(),n)
        shuffled=np.mean([logscore(p[np.arange(len(h)),perm],n) for perm in r["perms"]])
        mix=logscore(((p.sum(1,dtype=np.float64)-p.diagonal())/(len(h)-1)).clip(0,1),n)
        ey=entropy(y,n)
        ef=entropy(free,n)
        er=r["entropy"]
        paired_w1=wasserstein_distance(ey,er)
        shuffle_delta=max(abs(wasserstein_distance(ey[perm],er)-paired_w1) for perm in r["perms"])
        if shuffle_delta>1e-9:
            raise AssertionError("Shuffling changed the entropy distribution")
        q=np.quantile(ef,[.25,.5,.75])-np.quantile(er,[.25,.5,.75])
        rows.append(dict(**asdict(c),nll=aligned,shuffled_nll=float(shuffled),gain=float(shuffled-aligned),
                    mixture_nll=mix,mixture_gain=mix-aligned,oracle_nll=r["oracle"],uniform_nll=n,
                    real_history_w1=paired_w1,shuffle_w1_change=shuffle_delta,free_w1=wasserstein_distance(ef,er),
                    floor=wasserstein_distance(entropy(r["truth"],n),er),q25=q[0],q50=q[1],q75=q[2],
                    free_energy=fidelity_energy(free,r["ref"]),
                    paired_fidelity=float(np.mean(abs((r["truth"].conj()*y).sum(1))**2)),
                    shuffle_same_history=float(np.mean([np.all(h==h[perm],axis=1).mean() for perm in r["perms"]]))))
    return rows


def attraction_weights(x,y,actions,row_only,diagnose=True):
    """Keep the legacy drift formula, switching only the column normalization."""
    anchors=torch.cat([y,x.detach()])
    m=moments(anchors,actions)
    cross=overlap(x,anchors)+.15*product(moments(x,actions),m)
    with torch.no_grad():
        b=len(y)
        gram=overlap(anchors,anchors)+.15*product(m,m)
        diag=gram.diagonal()
        dist=(diag[b:,None]+diag[None,:]-2*gram[b:]).clamp_min(0).sqrt()
        ids=torch.arange(b)
        dist[ids,b+ids]=0
        scale=dist.mean().clamp_min(1e-6)
        weight=torch.zeros_like(dist)
        derivative=torch.zeros_like(dist[:,:b])
        for temp in TEMPERATURES:
            logits=-dist/(temp*scale)
            logits[ids,b+ids]=-torch.inf
            row=logits.softmax(1)
            affinity=row if row_only else (row*logits.softmax(0)).sqrt()
            pos,neg=affinity[:,:b],affinity[:,b:]
            coef=torch.cat([pos*neg.sum(1,keepdim=True),-neg*pos.sum(1,keepdim=True)],1)
            rms=((coef@gram*coef).sum(1).mean().clamp_min(1e-16)).sqrt()
            weight+=coef/(len(TEMPERATURES)*rms*scale)
            if diagnose:
                d=dist[:,:b]
                derivative+=torch.where(d>0,logits[:,:b].exp()/(temp*scale*d.clamp_min(1e-8)),0.)
    return -(cross*weight).sum(1).mean(),weight[:,:b].sum(0),derivative.sum(0)


def objective(arm,x,y,actions):
    if arm=="born":
        return -(inner(y,x).abs().square()+1e-8).log().mean()
    if arm.startswith("mmd"):
        return marginal_mmd(x,y,actions)
    if arm=="ar":
        return attraction(x,y,actions,TEMPERATURES)
    if arm.startswith("row"):
        return attraction_weights(x,y,actions,True,False)[0]
    raise ValueError(arm)


def diagnostic_batches(n,family,seed,cs,data):
    batches=[]
    for angle in (0.,.5,1.):
        choices=[j for j,c in enumerate(cs) if c.angle==angle]
        gen=rng(seed,3508,int(angle*2))
        for _ in range(4):
            j=int(gen.choice(choices))
            d=data[j]
            ix=gen.integers(len(d["hist"]),size=16)
            iy=gen.integers(len(d["hist"]),size=16)
            y=d["states"][d["inverse"][iy]]
            ent=entropy(y.numpy(),n).astype(float)
            true,_=source(n,family,seed,cs[j],len(iy),None,d["hist"][iy].numpy())
            batches.append((cs[j],d["hist"][ix],y,ent,entropy(true,n).astype(float)))
    return batches


@torch.no_grad()
def probes(model,batches,actions):
    rows=[]
    for c,h,y,ent,truth in batches:
        x=model(c,h)
        _,ar,mmd=attraction_weights(x,y,actions,False)
        _,row,_=attraction_weights(x,y,actions,True)
        for name,w in (("ar",ar),("row",row),("mmd",mmd)):
            w=w.double().numpy()
            if w.sum()<=0:
                raise FloatingPointError("Zero total positive target coefficient")
            w=w/w.sum()
            result=dict(angle=c.angle,rule=name,effective_targets=1/(w@w))
            for label,e in (("rec",ent),("true",truth)):
                above=e>np.median(e)+1e-6
                result.update({label+"_weighted_entropy":w@e,label+"_mean_entropy":e.mean(),
                               label+"_high_mass":w[above].sum(),label+"_high_fraction":above.mean()})
            rows.append(result)
    return rows
