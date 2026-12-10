"""Descent directions in a shared continuous observable feature space."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import softmax
from numba import njit


def paper_field(x,y,temp):
    pos=cdist(x,y); neg=cdist(x,x)
    logits=-np.concatenate((pos,neg),axis=1)/temp
    logits[np.arange(len(x)),len(y)+np.arange(len(x))]=-np.inf
    a=np.sqrt(softmax(logits,axis=1)*softmax(logits,axis=0))
    ap,an=a[:,:len(y)],a[:,len(y):]
    return (ap@y)*an.sum(axis=1,keepdims=True)-(an@x)*ap.sum(axis=1,keepdims=True)


def frozen_target(x,y,base,scale,variant="drift"):
    # Appendix A.6, equations 18–26. Each frozen normalized drift
    # contributes one MSE. Summing targets gives the same update direction.
    d=x.shape[1]; s=base/np.sqrt(d); pred=x/s; data=y/s
    temperatures=((.02,.05,.2),(.10,.25,.60))[scale]
    total=np.zeros_like(x)
    for t in temperatures:
        tau=t*np.sqrt(d)
        if variant=="drift":
            v=paper_field(pred,data,tau)
        elif variant=="row":
            neg=-cdist(pred,pred)/tau
            np.fill_diagonal(neg,-np.inf)
            v=softmax(-cdist(pred,data)/tau,axis=1)@data-softmax(neg,axis=1)@pred
        elif variant=="attract":
            # Same Alg. 2 coefficients; remove the negative displacement term.
            lp=-cdist(pred,data)/tau; ln=-cdist(pred,pred)/tau
            np.fill_diagonal(ln,-np.inf)
            logits=np.c_[lp,ln]
            a=np.sqrt(softmax(logits,0)*softmax(logits,1))
            ap,an=a[:,:len(data)],a[:,len(data):]
            v=an.sum(1,keepdims=True)*(ap@data-ap.sum(1,keepdims=True)*pred)
        else:
            raise ValueError(variant)
        total+=v/max(float(np.sqrt(np.mean(v*v))),1.e-12)
    return pred+total,s


@njit(cache=True)
def plan(cost,eps):
    b,c=cost.shape
    mat=np.exp(-cost/eps); mat_t=np.ascontiguousarray(mat.T)
    v=np.ones(c)
    for i in range(400):
        u=(1./b)/(mat@v)
        v=(1./c)/(mat_t@u)
        if i%5==4 and np.max(np.abs(u*(mat@v)-1./b))<1.e-7:
            break
    return (u.reshape((b,1))*mat)*v.reshape((1,c))


def direction(method,x,y,scale,base=None):
    cross=cdist(x,y); own=cdist(x,x)
    if base is None:
        base=max(float(np.concatenate((cross,own),axis=1).mean()),.02)
    if method in ("drift","row","attract"):
        target,s=frozen_target(x,y,base,scale,method)
        return (target-x/s)/s
    dx=y[None,:,:]-x[:,None,:]
    dq=x[None,:,:]-x[:,None,:]
    if method=="mmd":
        result=np.zeros_like(x)
        for h in np.array(((.3,.65,1.2),(.55,1.,1.8))[scale])*base:
            a=np.exp(-.5*(cross/h)**2)/len(y)
            b=np.exp(-.5*(own/h)**2)/(len(x)-1); np.fill_diagonal(b,0)
            result+=(np.einsum("ij,ijd->id",a,dx)-np.einsum("ij,ijd->id",b,dq))/h**2
        return result/3
    if method=="ratio":
        # Gradient in the query x of a frozen Gaussian KDE log density ratio.
        h=(.32,.70)[scale]*base
        lp=-.5*(cross/h)**2; lq=-.5*(own/h)**2
        np.fill_diagonal(lq,-np.inf)
        a,b=softmax(lp,axis=1),softmax(lq,axis=1)
        return (a@y-b@x)/h**2
    if method=="sinkhorn":
        eps=(.22,.55)[scale]*base**2
        a=plan(.5*cross**2,eps); b=plan(.5*own**2,eps)
        b=.5*(b+b.T)
        return len(x)*(np.einsum("ij,ijd->id",a,dx)-np.einsum("ij,ijd->id",b,dq))
    raise ValueError(method)
