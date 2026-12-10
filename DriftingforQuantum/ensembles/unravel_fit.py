"""Matched shallow circuits learned from measured trajectories or an oracle."""
import time

import numpy as np
import torch
from scipy.stats import wasserstein_distance
from torch import nn

from guarded_ar import TEMPERATURES
from models import inner
from scale_study import attraction,pauli_actions
from unravel_source import (MAX_HISTORY,codes,entropy,estimate_states,events,
                            gate_cost,product_kets,readout,second,trajectories,direct_second)


def rng(seed,*tags):
    return np.random.default_rng([seed,*tags])


def records(folder,n,family,seed,cs,total,progress):
    path=folder/"shots.npz"
    if path.exists():
        with np.load(path) as f:
            return [(f[f"h{i}"],f[f"a{i}"],f[f"o{i}"]) for i in range(len(cs))],float(f["generation_seconds"])
    start_time=time.perf_counter()
    arr={}
    rows=[]
    for i,c in enumerate(cs):
        progress(i,len(cs))
        gen=rng(seed,401,i)
        histories=[]; axes=[]; outcomes=[]
        for start in range(0,total,128):
            x,h=trajectories(n,family,seed,c,min(128,total-start),gen)
            a,o=readout(x,n,gen)
            histories.append(h); axes.append(a); outcomes.append(o)
        h,a,o=map(np.concatenate,(histories,axes,outcomes))
        arr.update({f"h{i}":h,f"a{i}":a,f"o{i}":o})
        rows.append((h,a,o))
    tmp=path.with_suffix(".tmp")
    elapsed=time.perf_counter()-start_time
    with tmp.open("wb") as f:
        np.savez_compressed(f,generation_seconds=elapsed,**arr)
    tmp.replace(path)
    return rows,elapsed


class HistoryBank:
    """Use measured prefixes, extend beyond observed times using measured transitions."""
    def __init__(self,n,cs,logs):
        self.n,self.cs,self.logs=n,cs,logs
        self.tables={}
        for i,c in enumerate(cs):
            h=logs[i]
            table=np.ones((4,2))
            for j in range(2,events(n,c.time)):
                np.add.at(table,(2*h[:,j-2]+h[:,j-1],h[:,j]),1)
            self.tables[i]=table[:,1]/table.sum(1)

    def index(self,c):
        eligible=range(len(self.cs))
        # Prefer the shortest sufficiently long record of the closest circuit.
        return min(eligible,key=lambda i:(abs(self.cs[i].angle-c.angle),
                   (self.cs[i].u-c.u)**2+(self.cs[i].v-c.v)**2,
                   self.cs[i].time<c.time,abs(self.cs[i].time-c.time)))

    def sample(self,c,count,gen):
        i=self.index(c); source=self.logs[i]
        h=source[gen.integers(len(source),size=count)].copy()
        length=events(self.n,c.time)
        for j in range(events(self.n,self.cs[i].time),length):
            h[:,j]=gen.random(count)<self.tables[i][2*h[:,j-2]+h[:,j-1]]
        h[:,length:]=0
        return h


def measured_bank(n,cs,raw,budget):
    sets=[]; logs=[]
    for c,(h,a,o) in zip(cs,raw,strict=True):
        h,a,o=h[:budget],a[:budget],o[:budget]
        vec=product_kets(a,o)
        states,inv,counts=estimate_states(vec,codes(h))
        logs.append(h)
        sets.append(dict(hist=torch.from_numpy(h),axes=a,outcome=o,states=torch.from_numpy(states),
                         inverse=inv,repeat_mass=float(counts[counts>=2].sum()/len(h))))
    return sets,HistoryBank(n,cs,logs)


def oracle_bank(n,family,seed,cs,count):
    sets=[]; logs=[]
    for i,c in enumerate(cs):
        x,h=trajectories(n,family,seed,c,count,rng(seed,402,i))
        logs.append(h)
        sets.append(dict(hist=torch.from_numpy(h),states=torch.from_numpy(x),inverse=np.arange(count)))
    return sets,HistoryBank(n,cs,logs)


class Circuit(nn.Module):
    def __init__(self,n,depth):
        super().__init__()
        self.n,self.depth=n,depth
        self.hist=nn.GRU(3,24,batch_first=True)
        self.head=nn.Sequential(nn.Linear(28,64),nn.Tanh(),nn.Linear(64,2*n*(depth+1)))
        bits=(torch.arange(2**n)[None,:]>>torch.arange(n-1,-1,-1)[:,None])&1
        self.register_buffer("sign",(2*bits-1).float())
        self.register_buffer("flip",torch.arange(2**n)[None,:]^(1<<torch.arange(n-1,-1,-1)[:,None]))
        self.register_buffer("cz",torch.stack([1-2*((bits[j%2:n-1:2]*bits[j%2+1:n:2]).sum(0)%2)
                                              for j in range(depth)]))
        phase=(torch.arange(MAX_HISTORY)+n//2-1)*2*torch.pi/n
        self.register_buffer("sites",torch.stack([phase.cos(),phase.sin()],1))

    def forward(self,c,history):
        b=len(history); length=events(self.n,c.time)
        h=torch.cat([(2*history[:,:length].float()-1)[:,:,None],
                     self.sites[None,:length].expand(b,-1,-1)],2)
        _,hidden=self.hist(h)
        cond=hidden.new_tensor(c.vector()).expand(b,4)
        angles=self.head(torch.cat([hidden[0],cond],1)).reshape(b,self.depth+1,self.n,2)
        x=torch.zeros((b,2**self.n),dtype=torch.complex64)
        x[:,0]=1
        for j,layer in enumerate(angles.unbind(1)):
            for i in range(self.n):
                y,z=(layer[:,i,:]/2).unbind(1)
                x=(y.cos()[:,None]*x+y.sin()[:,None]*self.sign[i]*x[:,self.flip[i]])*torch.exp(1j*z[:,None]*self.sign[i])
            if j<self.depth:
                x=x*self.cz[j]
        return x


def references(n,family,seed,test_cs,count,shots,progress):
    ref=[]
    for i,c in enumerate(test_cs):
        progress(i,len(test_cs))
        one,h=trajectories(n,family,seed,c,count,rng(seed,701,i))
        two,_=trajectories(n,family,seed,c,count,rng(seed,702,i))
        e1,e2=entropy(one,n),entropy(two,n)
        m1,m2=second(one,n),second(two,n)
        gen=rng(seed,704,i)
        raw=[]; angles=[]; observations=[]
        for start in range(0,max(shots),128):
            x,b=trajectories(n,family,seed,c,min(128,max(shots)-start),gen)
            a,o=readout(x,n,gen)
            raw.append(b); angles.append(a); observations.append(o)
        raw,angles,observations=map(np.concatenate,(raw,angles,observations))
        direct={}
        for b in shots:
            mom,covered=direct_second(angles[:b],observations[:b],raw[:b],n)
            direct[b]=dict(covered=covered,moment_rmse=None if mom is None else float(np.mean((m1-mom)**2)**.5))
        # Warm routing and time the same batch size used for generated trajectories.
        latency=[]
        for _ in range(4):
            t=time.perf_counter()
            trajectories(n,family,seed,c,32,gen)
            latency.append((time.perf_counter()-t)/32)
        ref.append(dict(ent=e1,mom=m1,entropy_floor=wasserstein_distance(e1,e2),
                        moment_floor=float(np.mean((m1-m2)**2)**.5),direct=direct,
                        source_seconds=float(np.median(latency)),source_cx=gate_cost(n,family,c.time,c.angle)))
    return ref


def physics(x,n,r):
    return dict(entropy_w1=wasserstein_distance(entropy(x,n),r["ent"]),
                moment_rmse=float(np.mean((second(x,n)-r["mom"])**2)**.5))


def evaluate(model,n,cs,bank,refs,seed,count):
    rows=[]
    with torch.no_grad():
        for i,(c,r) in enumerate(zip(cs,refs,strict=True)):
            gen=rng(seed,705,i)
            outputs=[]; times=[]
            for _ in range((count+31)//32):
                start=time.perf_counter()
                h=bank.sample(c,32,gen)
                outputs.append(model(c,torch.from_numpy(h)).numpy())
                times.append((time.perf_counter()-start)/32)
            x=np.concatenate(outputs)[:count]
            rows.append(dict(**physics(x,n,r),sample_seconds=float(np.median(times))))
    return rows


def nearest(n,cs,test_cs,data,refs,seed,count):
    out=[]
    for i,(c,r) in enumerate(zip(test_cs,refs,strict=True)):
        k=min(range(len(cs)),key=lambda j:(abs(cs[j].angle-c.angle),abs(cs[j].time-c.time),
                                           (cs[j].u-c.u)**2+(cs[j].v-c.v)**2))
        d=data[k]
        idx=rng(seed,705,i).integers(len(d["inverse"]),size=count)
        x=d["states"][d["inverse"][idx]].numpy()
        out.append(physics(x,n,r))
    return out


def fit(n,depth,arm,cs,data,bank,test_cs,refs,seed,steps,count,stop,notify):
    torch.manual_seed(seed+921)
    model=Circuit(n,depth)
    opt=torch.optim.Adam(model.parameters(),lr=.003)
    gen=rng(seed,812)
    ref_rng=rng(seed,813)
    actions=pauli_actions(n)
    started=time.perf_counter()
    diagnostic_seconds=0.
    half=None
    batch=16
    for t in range(steps):
        if t%16==0 and stop.exists():
            raise InterruptedError("Interrupted training")
        if t%64==0:
            notify(t,steps)
        i=gen.integers(len(cs))
        d=data[i]
        idx=gen.integers(len(d["hist"]),size=batch)
        x=model(cs[i],d["hist"][idx])
        if arm=="born":
            kets=torch.from_numpy(product_kets(d["axes"][idx],d["outcome"][idx]))
            loss=-torch.log(inner(kets,x).abs().square()+1e-8).mean()
        elif arm=="ar":
            ids=ref_rng.integers(len(d["inverse"]),size=batch)
            y=d["states"][d["inverse"][ids]]
            loss=attraction(x,y,actions,(.02,.05,.2))
        else:
            y=d["states"][idx]
            loss=(1-inner(x,y).abs().square()).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
        opt.step()
        if t+1==steps//2:
            at=time.perf_counter()
            ix=np.linspace(0,len(test_cs)-1,min(8,len(test_cs)),dtype=int)
            half=evaluate(model,n,[test_cs[j] for j in ix],bank,[refs[j] for j in ix],seed,min(count,64))
            diagnostic_seconds+=time.perf_counter()-at
    elapsed=time.perf_counter()-started-diagnostic_seconds
    rows=evaluate(model,n,test_cs,bank,refs,seed,count)
    last=evaluate(model,n,[test_cs[j] for j in ix],bank,[refs[j] for j in ix],seed,min(count,64))
    return dict(train_seconds=elapsed,rows=rows,
                late_entropy_change=float(np.mean([a["entropy_w1"]-b["entropy_w1"] for a,b in zip(last,half)])),
                cx=sum(len(range(j%2,n-1,2)) for j in range(depth)),
                params=sum(p.numel() for p in model.parameters()))
