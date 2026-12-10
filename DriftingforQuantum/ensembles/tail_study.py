"""Held-out quantiles, cheap rate predictions, and independent shot diagnostics."""
import numpy as np

from conditional_trial import source
from unravel_fit import rng
from unravel_source import ANGLES, codes, entropy, events, readout


def site_purity(states,n):
    left=n//2-1
    view=states.reshape(len(states),2**left,2,-1)
    rho=np.einsum("baic,bajc->bij",view,view.conj())
    return np.sum(abs(rho)**2,axis=(1,2))


def shot_lower_bound(h,axes,out,n):
    """Purity after forgetting all but the first history bit, one central qubit."""
    site=n//2-1
    signs=1-2*((out.astype(np.int64)>>(n-1-site))&1)
    shadow=3*np.eye(3)[axes[:,site]]*signs[:,None]
    value=0.
    for label in (0,1):
        obs=shadow[h[:,0]==label]
        k=len(obs)
        purity=.5
        if k>1:
            total=obs.sum(0)
            purity+=.5*(total@total-(obs**2).sum())/(k*(k-1))
        value+=k*purity/len(h)
    return float(value)


def references(n,family,seed,eval_cs,count):
    first=[]; second=[]; bounds=[]; purity=[]
    for i,c in enumerate(eval_cs):
        x,_=source(n,family,seed,c,count,rng(seed,4211,i))
        y,h=source(n,family,seed,c,count,rng(seed,4212,i))
        axes,out=readout(y,n,rng(seed,4213,i))
        first.append(entropy(x,n)); second.append(entropy(y,n))
        bounds.append(shot_lower_bound(h,axes,out,n))
        purity.append(site_purity(x,n).mean())
    return dict(reference=np.array(first),repeat=np.array(second),shot_bound=np.array(bounds),
                exact_site_purity=np.array(purity))


def exact_targets(n,family,seed,cs,data):
    import torch
    sets=[]
    for c,row in zip(cs,data,strict=True):
        _,first=np.unique(row["inverse"],return_index=True)
        histories=row["hist"].numpy()[first]
        states=np.concatenate([source(n,family,seed,c,len(h),None,h)[0]
                               for h in np.array_split(histories,(len(histories)+63)//64)])
        sets.append(dict(hist=row["hist"],inverse=row["inverse"],states=torch.from_numpy(states)))
    return sets


def direct_features(train_controls,test_controls,train_entropy,repeat_mass,tau):
    """All features at a new control use only the measured training pool."""
    mid=train_controls[:,3]==.5
    train=train_controls[mid,:3]
    events=(train_entropy[mid]<tau).mean(axis=1)
    lower=np.quantile(train_entropy[mid],.25,axis=1)
    dist=((test_controls[:,None,:2]-train[None,:,:2])**2).sum(2)
    dist+=((test_controls[:,None,2]-train[None,:,2])/3)**2
    cheap={"nearest":events[np.argmin(dist,axis=1)],"pooled":np.full(len(dist),events.mean())}
    for bandwidth in (.35,1.,2.):
        w=np.exp(-(dist-dist.min(1,keepdims=True))/(2*bandwidth**2))
        w/=w.sum(1,keepdims=True)
        cheap[str(bandwidth)]=w@events
        if bandwidth==1.:
            features=np.column_stack((w@events,w@lower,w@repeat_mass[mid],dist.min(1),
                       test_controls[:,:2],test_controls[:,2]/9))
    return cheap,features


def full_record_features(n,controls,records,test,family):
    """Direct regression inputs using public controls and all raw training shots."""
    summary=[]
    sites=(n//2-1,n//2)
    for c,(history,axes,out) in zip(controls,records,strict=True):
        h=history[:,:events(n,int(c[2]))]
        _,counts=np.unique(codes(h),return_counts=True)
        bit_sign=1-2*((out.astype(np.int64)[:,None]>>(n-1-np.array(sites)))&1)
        pair=bit_sign.prod(1)
        corr=[9*np.mean(pair*(axes[:,sites[0]]==a)*(axes[:,sites[1]]==a)) for a in range(3)]
        mags=3*(bit_sign*(axes[:,sites]==2)).mean(axis=0)
        summary.append([counts[counts>=2].sum()/len(h),h[:,0].mean(),
                        np.mean(h[:,1:]==h[:,:-1]),*mags,*corr])
    summary=np.array(summary)
    parts=[test[:,:2],test[:,2:3]/9,
           np.tile([family==f for f in ("ising","xxz","brick","xy")],(len(test),1))]
    for angle in ANGLES:
        mask=controls[:,3]==angle
        train=controls[mask,:3]
        dist=((test[:,None,:2]-train[None,:,:2])**2).sum(2)
        dist+=((test[:,None,2]-train[None,:,2])/3)**2
        weight=np.exp(-.5*(dist-dist.min(1,keepdims=True)))
        parts.append((weight/weight.sum(1,keepdims=True))@summary[mask])
    return np.column_stack(parts)


def ridge_fit(features,targets,penalty=.02):
    m=features.mean(0); sd=features.std(0)
    sd[sd<1e-7]=1.
    z=(features-m)/sd
    coef=np.linalg.solve(z.T@z+len(z)*penalty*np.eye(z.shape[1]),z.T@(targets-targets.mean()))
    return dict(mean=m.tolist(),sd=sd.tolist(),coef=coef.tolist(),intercept=float(targets.mean()))


def ridge_predict(features,rule):
    return np.clip((features-rule["mean"])/rule["sd"]@rule["coef"]+rule["intercept"],0,1)


def quantiles(samples):
    return np.quantile(samples,(.25,.75),axis=1).T
