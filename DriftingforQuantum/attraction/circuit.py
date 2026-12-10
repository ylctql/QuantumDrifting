"""Exact simulator for this gate layout, and its finite-shot readout."""
import numpy as np
from numba import njit
from functools import lru_cache


@lru_cache(None)
def layout(n):
    idx=np.arange(2**n); perm=idx.copy()
    for src in range(1,n,2):
        perm ^= ((perm >> src)&1) << ((src+1)%n)
    masks=[1<<i for i in range(n)]+[3<<i for i in range(0,n,2)]+[(1<<n)-1]
    signs=np.array([[1-2*((int(v)&m).bit_count()%2) for m in masks] for v in perm])/np.sqrt(len(masks))
    subset=np.array([[sum(((int(perm[1<<(2*i+j)])&m).bit_count()%2)<<j for j in range(2))
                      for i in range(n//2)] for m in masks])
    return perm,signs,subset


def latent(rng,b,task):
    if task=="clusters":
        return np.column_stack((np.where(rng.random(b)<.35,-1.,1.),rng.uniform(-.5,.5,(b,2))))
    t=rng.uniform(-np.pi,np.pi,b)
    return np.column_stack((np.cos(t),np.sin(t),np.cos(2*t)))


def encoded(z,n):
    phase=2*np.pi*np.arange(n)/n
    return np.ascontiguousarray(.9*z[:,0:1]*np.cos(phase)+.85*z[:,1:2]*np.sin(phase)+
                                .32*z[:,2:3]*(-1.)**np.arange(n))


def teacher(task):
    if task=="clusters":
        return np.array([1.20,-.80,1.50,.65,-1.35,.90,.55,-.65])
    return np.array([-.90,1.30,.80,-1.40,1.15,-.70,1.20,.55])


@njit(cache=True)
def blocks(theta,a):
    n=len(a); probs=np.empty((n//2,4))
    for l in range(n//2):
        i=2*l
        ca,sa=np.cos((a[i]+theta[i])/2),np.sin((a[i]+theta[i])/2)
        cb,sb=np.cos((a[i+1]+theta[i+1])/2),np.sin((a[i+1]+theta[i+1])/2)
        h=.44+.09*(i%3)
        k=-.55+.08*(i%3)
        if n==6 and i==0:
            h+=theta[6]; k+=theta[7]
        u,v=np.cos(h/2),np.sin(h/2)
        w,t=np.cos(k/2),np.sin(k/2)
        # CX from low bit to high bit followed by Ry(h) and Ry(k).
        x0,x1,x2,x3=ca*cb,sa*sb,ca*sb,sa*cb
        x0,x1=u*x0-v*x1,v*x0+u*x1
        x2,x3=u*x2-v*x3,v*x2+u*x3
        probs[l,0]=(w*x0-t*x2)**2; probs[l,2]=(t*x0+w*x2)**2
        probs[l,1]=(w*x1-t*x3)**2; probs[l,3]=(t*x1+w*x3)**2
    return probs


@njit(cache=True)
def exact_feature(probs,subset):
    d=len(subset)
    moment=np.empty_like(probs)
    for i in range(len(probs)):
        a,b,c,e=probs[i]
        moment[i,0]=1.; moment[i,1]=a-b+c-e; moment[i,2]=a+b-c-e; moment[i,3]=a-b-c+e
    f=np.full(d,1./np.sqrt(d))
    for j in range(d):
        for l in range(len(probs)):
            f[j]*=moment[l,subset[j,l]]
    return f


@njit(cache=True)
def sample_feature(probs,shots,signs):
    d=signs.shape[1]; out=np.zeros(d)
    for s in range(len(shots)):
        state=0
        for l in range(len(probs)):
            u=shots[s,l]; a,b,c,_=probs[l]
            idx=0 if u<a else (1 if u<a+b else (2 if u<a+b+c else 3))
            state |= idx<<(2*l)
        out+=signs[state]
    return out/len(shots)


@njit(cache=True)
def readout(theta,angles,signs,subset,uniforms,exact):
    out=np.empty((len(angles),len(subset)))
    for i in range(len(angles)):
        p=blocks(theta,angles[i])
        out[i]=exact_feature(p,subset) if exact else sample_feature(p,uniforms[i],signs)
    return out


@njit(cache=True)
def pullback(theta,angles,signs,subset,field,uniforms,exact):
    grad=np.zeros(len(theta))
    for j in range(len(theta)):
        for t in range(2):
            sg=1-2*t; th=theta.copy(); th[j]+=sg*np.pi/2
            for i in range(len(angles)):
                probs=blocks(th,angles[i])
                f=exact_feature(probs,subset) if exact else sample_feature(probs,uniforms[j,t,i],signs)
                grad[j]+=sg*.5*np.dot(f,field[i])/len(angles)
    return grad


@njit(cache=True)
def marginal(theta,angles,perm):
    out=np.zeros(len(perm))
    for a in angles:
        p=blocks(theta,a)
        for v in range(len(perm)):
            prob=1.
            for l in range(len(p)):
                prob*=p[l,(v>>(2*l))&3]
            out[perm[v]]+=prob
    return out/len(angles)
