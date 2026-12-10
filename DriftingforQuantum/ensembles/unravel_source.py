"""Local monitored chains with exactly the same unconditional dephasing map."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import math

import numpy as np
from scipy.linalg import expm

from data import X, Y, Z


SIZES = (4,6,8,10)
FAMILIES = ("ising","xxz","brick")
ANGLES = (0.,.5,1.)  # fractions of pi/4
TRAIN_TIMES = (3,6,9)
TEST_TIMES = (3,6,7,9,12)
BUDGETS = (256,1024)
DEPTHS = (2,6)
TRAIN_INSTANCES, TEST_INSTANCES = 6,3
MAX_TIME = max(TEST_TIMES)
MAX_HISTORY = (max(SIZES)*MAX_TIME+3)//6
PAULI = (X,Y,Z)
H = np.array([[1,1],[1,-1]],complex)/np.sqrt(2)
EIGEN = np.stack((H, np.diag([1,1j])@H,np.eye(2)))
COUPLINGS = np.stack([np.kron(p,p) for p in PAULI])


@dataclass(frozen=True)
class Condition:
    u: float
    v: float
    time: int
    angle: float
    instance: int

    def vector(self):
        return [self.u,self.v,self.time/9,self.angle]


def conditions(seed,stage,short=False):
    times = TRAIN_TIMES if stage=="train" else TEST_TIMES
    count = TRAIN_INSTANCES if stage=="train" else TEST_INSTANCES
    rng = np.random.default_rng([seed,101 if stage=="train" else 202])
    return [Condition(float(u),float(v),t,a,i)
            for i,(u,v) in enumerate(rng.uniform(-1,1,(count if not short else 1,2)))
            for t in (times if not short else (times[-1],))
            for a in (ANGLES if stage=="train" else (0.,.25,.5,1.))]


def one_qubit(y,z):
    c,s = np.cos(y/2),np.sin(y/2)
    return np.diag(np.exp(.5j*np.array([-z,z])))@np.array([[c,-s],[s,c]])


@lru_cache(maxsize=128)
def layers(n,family,seed,u,v):
    rng = np.random.default_rng([seed,831,FAMILIES.index(family),n])
    out = []
    for j in range(MAX_TIME):
        gates = []
        for i in range(n):
            shift = rng.uniform(-.5,.5)
            if family=="xxz":
                gate = one_qubit(0.,shift+.6*v)
            elif family=="ising":
                gate = one_qubit(.9+.32*u,.4*v+.2*(-1)**i)
            else:
                gate = one_qubit(rng.uniform(-2,2)+u,rng.uniform(-2,2)+v)
            gates.append((i,1,gate.astype(np.complex64)))
        for i in range(j%2,n-1,2):
            if family=="ising":
                generator = (.64+.2*v)*COUPLINGS[2]
            elif family=="xxz":
                generator = (.65+.18*u)*(COUPLINGS[0]+COUPLINGS[1])+(.33+.25*v)*COUPLINGS[2]
            else:
                weights = rng.uniform(-.9,.9,3)+np.array([.3*u,.2*v,-.2*u])
                generator = np.einsum("i,ijk->jk",weights,COUPLINGS)
            gates.append((i,2,expm(-1j*generator).astype(np.complex64)))
        out.append(gates)
    return out


def gate_cost(n,family,time,angle):
    # Explicit native decomposition: Rzz uses two CX. Generic Cartan/XXZ uses
    # three. Endpoints use a classical random Z or a native mid-circuit Z readout.
    pairs = sum(len(range(j%2,n-1,2)) for j in range(time))
    return pairs*(2 if family=="ising" else 3) + (events(n,time) if 0<angle<1 else 0)


def events(n,depth):
    # Match the integrated number of monitoring events per site across sizes.
    return (n*depth+3)//6


def kraus(angle):
    if angle==1:
        return np.array([[1.,0.],[0.,-1.]])
    a = angle*np.pi/4
    c,s = np.cos(a),np.sin(a)
    return np.array([[c+s,c-s],[c-s,-s-c]])/np.sqrt(2)


def trajectories(n,family,seed,c,num,rng):
    dim=2**n
    x=np.zeros((num,dim),np.complex64)
    x[:,int("01"*(n//2),2)] = 1
    logs=np.zeros((num,MAX_HISTORY),np.int8)
    diag=kraus(c.angle)
    for j,gates in enumerate(layers(n,family,seed,c.u,c.v)[:c.time]):
        for i,w,g in gates:
            view=x.reshape(num,-1,2**w,2**(n-i-w))
            x=np.einsum("kl,balt->bakt",g,view).reshape(num,dim)
        for k in range(events(n,j),events(n,j+1)):
            site=(n//2-1+k)%n
            bit=(np.arange(dim)>>(n-1-site))&1
            pop=np.stack([np.sum(np.abs(x[:,bit==v])**2,axis=1) for v in (0,1)],axis=1)
            p=pop@(diag**2).T
            p1=p[:,1]/p.sum(axis=1)
            b=(rng.random(num)<p1.clip(0,1)).astype(np.int8)
            logs[:,k]=b
            x*=diag[b[:,None],bit[None,:]]
            x/=np.linalg.norm(x,axis=1,keepdims=True).clip(1e-12)
    return x,logs


def readout(x,n,rng):
    count=len(x)
    axes=rng.integers(0,3,(count,n),dtype=np.int8)
    for i in range(n):
        view=x.reshape(count,-1,2,2**(n-i-1))
        x=np.einsum("bjk,bajt->bakt",EIGEN[axes[:,i]].conj().astype(np.complex64),view).reshape(count,-1)
    cum=np.cumsum(np.abs(x)**2,axis=1)
    return axes,((rng.random(count)*cum[:,-1])[:,None]>cum).sum(1).astype(np.int16)


def product_kets(axes,outcomes):
    n=axes.shape[1]
    v=np.ones((len(axes),1),np.complex64)
    for i in range(n):
        bit=(outcomes>>(n-i-1))&1
        local=EIGEN[axes[:,i],:,bit].astype(np.complex64)
        v=(v[:,:,None]*local[:,None,:]).reshape(len(axes),-1)
    return v


def codes(history):
    return history.astype(np.int32)@(1<<np.arange(history.shape[1],dtype=np.int32))


def estimate_states(kets,labels):
    """Regularized pure-state likelihood fit separately within each measured history."""
    ids,inv,counts=np.unique(labels,return_inverse=True,return_counts=True)
    result=np.empty((len(ids),kets.shape[1]),np.complex64)
    order=np.argsort(inv,kind="stable")
    for k,rows in enumerate(np.split(order,np.cumsum(counts)[:-1])):
        v=kets[rows]
        z=v[0].copy()
        if len(v)>1:
            z=v.sum(0)
            z/=max(np.linalg.norm(z),1e-12)
            bras=v.conj()
            for _ in range(8):
                amp=bras@z
                force=(amp/(np.abs(amp)**2+1e-7))@v/len(v)
                direction=force-z*np.vdot(z,force)
                direction/=max(1.,np.linalg.norm(direction))
                base=np.log(np.abs(amp)**2+1e-7).mean()
                for step in (.6,.2,.06):
                    q=z+step*direction
                    q/=max(np.linalg.norm(q),1e-12)
                    if np.log(np.abs(bras@q)**2+1e-7).mean()>=base:
                        z=q
                        break
        result[k]=z
    return result,inv,counts


def entropy(x,n):
    schmidt=np.linalg.svd(x.reshape(-1,2**(n//2),2**(n//2)),compute_uv=False)
    return -np.log2(np.sum(schmidt**4,axis=1).clip(1/2**(n//2),1.))


def witnesses(n):
    i=n//2-1
    return [(i,i+1,"XZ"),(0,n-1,"YY"),(i,i+1,"ZY"),(0,1,"YX")]


@lru_cache(None)
def witness_actions(n):
    idx=np.arange(2**n)
    actions=[]
    for i,j,w in witnesses(n):
        flip=0
        phase=np.ones(len(idx),complex)
        for site,p in zip((i,j),w):
            mask=1<<(n-site-1)
            sign=1-2*((idx&mask)!=0)
            if p in "XY":
                flip^=mask
            if p in "ZY":
                phase*=sign
            if p=="Y":
                phase*=-1j
        actions.append((idx^flip,phase))
    return actions


def second(x,n):
    return np.array([np.mean((np.sum(x.conj()*x[:,idx]*ph,axis=1).real)**2)
                     for idx,ph in witness_actions(n)])


def direct_second(axes,outcomes,hist,n):
    # Within-history U statistic; average over shots from histories with >=2
    # appearances. Report their mass, as sparse histories change the estimand.
    _,inv,counts=np.unique(codes(hist),return_inverse=True,return_counts=True)
    good=counts>=2
    if not np.any(good):
        return None,0.
    est=[]
    for i,j,w in witnesses(n):
        sign=1-2*(((outcomes>>(n-1-i))^(outcomes>>(n-1-j)))&1)
        obs=9*sign*(axes[:,i]=="XYZ".index(w[0]))*(axes[:,j]=="XYZ".index(w[1]))
        sums=np.bincount(inv,obs,minlength=len(counts))
        sq=np.bincount(inv,obs**2,minlength=len(counts))
        est.append(float(np.sum(((sums**2-sq)[good])/(counts[good]-1))/counts[good].sum()))
    return np.array(est),float(counts[good].sum()/len(hist))


def sanity():
    rho=np.array([[.7,.19+.11j],[.19-.11j,.3]])
    for a in (*ANGLES,.31):
        ops=[np.diag(v) for v in kraus(a)]
        np.testing.assert_allclose(sum(k@rho@k.T for k in ops),np.diag(rho.diagonal()),atol=1e-12)
    bell=np.array([1.,0,0,1.])/math.sqrt(2)
    for a,want in ((0.,1.),(1.,0.)):
        for diag in kraus(a):
            v=bell*np.repeat(diag,2)
            np.testing.assert_allclose(entropy((v/np.linalg.norm(v))[None],2),want,atol=1e-12)
    for setting in product(range(3),repeat=2):
        axes=np.tile(setting,(4,1)); ket=product_kets(axes,np.arange(4))
        np.testing.assert_allclose(ket.conj()@ket.T,np.eye(4),atol=1e-6)
    for (i,j,word),(idx,phase) in zip(witnesses(4),witness_actions(4)):
        op=np.ones((1,1))
        for k in range(4):
            p=dict(zip((i,j),word)).get(k)
            op=np.kron(op,PAULI["XYZ".index(p)] if p else np.eye(2))
        np.testing.assert_allclose(op,np.eye(16)[idx]*phase[:,None])
