"""Independent checks on quantum simulation, Algorithm 2 and loss gradients."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import softmax
from circuit import layout,encoded,latent,readout,pullback,marginal
from objectives import frozen_target,paper_field,direction,plan


def dense(theta,a):
    n=len(a); d=2**n; ids=np.arange(d); psi=np.eye(1,d)[0]
    def ry(i,angle):
        other=ids^(1<<i)
        signs=np.where((ids>>i)&1,1,-1)
        return np.cos(angle/2)*psi+signs*np.sin(angle/2)*psi[other]
    def cx(i,j):
        return psi[ids^(((ids>>i)&1)<<j)]
    for i in range(n):
        psi=ry(i,a[i]+theta[i])
    for i in range(0,n,2):
        psi=cx(i,i+1)
        psi=ry(i,.44+.09*(i%3)+(theta[6] if n==6 and i==0 else 0))
        psi=ry(i+1,-.55+.08*(i%3)+(theta[7] if n==6 and i==0 else 0))
    for i in range(1,n,2):
        psi=cx(i,(i+1)%n)
    return psi**2


def validate():
    rng=np.random.default_rng(730)
    for n in (6,8):
        theta=rng.normal(size=8); a=encoded(latent(rng,8,"curve"),n)
        perm,signs,sub=layout(n)
        raw=np.array([dense(theta,ai) for ai in a])
        assert np.max(np.abs(marginal(theta,a,perm)-raw.mean(0)))<1.e-12
        xx=readout(theta,a,signs,sub,np.empty((0,0,0)),True)
        assert np.max(np.abs(xx-raw[:,perm]@signs))<1.e-12
        obs=readout(theta,a,signs,sub,rng.random((8,40000,n//2)),False)
        assert np.max(np.abs(xx-obs))<.012
    x=xx; y=rng.normal(0,.2,size=(8,len(sub))); b=len(x); i=np.arange(b)
    dp=cdist(x,y); dq=cdist(x,x); base=np.concatenate([dp,dq],1).mean()
    logits=-np.c_[dp,dq]/.4; logits[i,b+i]=-np.inf
    weights=np.sqrt(softmax(logits,0)*softmax(logits,1))
    ref=np.zeros_like(x)
    for h in range(b):
        for j in range(b):
            for k in range(b):
                ref[h]+=weights[h,j]*weights[h,b+k]*(y[j]-x[k])
    assert np.max(np.abs(ref-paper_field(x,y,.4)))<1.e-12
    targ,s=frozen_target(x,y,base,0)
    dummy_g=np.empty((0,0,0,0,0)); dummy=np.empty((0,0,0))
    g=pullback(theta,a,signs,sub,direction("drift",x,y,0,base),dummy_g,True)
    def loss(th):
        pred=readout(th,a,signs,sub,dummy,True)/s
        return .5*np.sum((pred-targ)**2)/b
    unit=np.eye(8)*1.e-5
    fd=np.array([(loss(theta-e)-loss(theta+e))/2.e-5 for e in unit])
    assert np.max(np.abs(fd-g))<1.e-7
    def ot(u,v):
        c=.5*cdist(u,v)**2; eps=.22*base**2; w=plan(c,eps)
        assert max(np.max(np.abs(w.sum(0)-1/b)),np.max(np.abs(w.sum(1)-1/b)))<1.e-5
        return (w*c).sum()+eps*np.sum(w*np.log(np.maximum(w*b*b,1.e-300)))
    def scalar(m,u):
        if m=="sinkhorn":
            return ot(u,y)-.5*ot(u,u)
        if m=="mmd":
            result=0.
            for h in np.array([.3,.65,1.2])*base:
                k=np.exp(-.5*(cdist(u,u)/h)**2); np.fill_diagonal(k,0)
                result+=.5*k.sum()/(b*(b-1))-np.mean(np.exp(-.5*(cdist(u,y)/h)**2))
            return result/3
        h=.32*base; q=np.exp(-.5*(cdist(u,x)/h)**2); np.fill_diagonal(q,0)
        return -np.mean(np.log(np.exp(-.5*(cdist(u,y)/h)**2).mean(1))-np.log(q.sum(1)/(b-1)))
    delta=rng.normal(size=x.shape)
    for method in ("mmd","sinkhorn","ratio"):
        deriv=(scalar(method,x-1.e-5*delta)-scalar(method,x+1.e-5*delta))/2.e-5
        assert abs(deriv-(direction(method,x,y,0,base)*delta).sum()/b)<1.e-5,method
    return "Verified dense circuits at both sizes, measurement sampling, Algorithm 2 against pair sums, frozen-target/parameter-shift and all three baseline gradients."
