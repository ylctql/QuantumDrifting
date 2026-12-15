"""NATIVE-063. Quantum axis programs, phase reward and compressed readouts."""
from free_group_bound import (np, json, sys, WEIGHT, DIRECTION, PHASE, R, SCALE, score,
                              diagonal, parallel)
from scipy.optimize import minimize


def sectors(n,m,degrees,check):
    z = R*np.cos(PHASE-np.deg2rad(degrees))
    parts = []
    for k in range(n%2,n+1,2):
        j = k/2
        p = diagonal(n,k,z)
        for t in range(n%2,2*n+k+1,2):
            L = t/2
            if j+L<m or abs(j-L)>n:
                continue
            # Couple (j,L) to l at fixed projection -m, then recouple.
            i = np.arange(k+1)
            i = i[abs(j-i-m)<=L]
            u = i-j
            v = -m-u
            mat = np.diag(j*(j+1)+L*(L+1)+2*u*v)
            off = np.sqrt(((j-u)*(j+u+1)*(L+v)*(L-v+1))[:-1])
            eig,U = np.linalg.eigh(mat+np.diag(off,1)+np.diag(off,-1))
            l = np.arange(int(max(abs(j-L),m)),int(j+L)+1)
            check(eig,l*(l+1))
            good = l<=n
            l = l[good]
            a = U[:,good]*np.sqrt((t+1)/(2*l+1))
            M = np.einsum("hi,ia,ib->hab",p[:,i],a,a)
            parts.append((l-m,M))
    norm = np.zeros((5,n-m+1))
    for idx,M in parts:
        norm[:,idx] += np.diagonal(M,axis1=1,axis2=2)
    check(norm,1.)
    return parts


def design(parts,size,limit):
    terms = [(idx,np.einsum("h,hij->ij",WEIGHT*DIRECTION,M)) for idx,M in parts]
    def objective(x):
        c = x/np.linalg.norm(x)
        g = np.zeros_like(c)
        value = 0.
        for idx,M in terms:
            y = c[idx]
            U,s,V = np.linalg.svd(M*np.outer(y,y))
            value += s.sum()
            g[idx] += 2*((U @ V).conj()*M).real @ y
        return 1-value,-(g-(c @ g)*c)/np.linalg.norm(x)
    x = np.ones(size)
    result = minimize(objective,x,method="BFGS",jac=True,options={"gtol":1.e-10,"maxiter":limit})
    return abs(result.x)/np.linalg.norm(result.x),float(result.fun*SCALE),int(result.nit)


def spectral(parts,c,check):
    laws = []
    for idx,M in parts:
        mat = M*np.outer(c[idx],c[idx])
        check(min(0.,np.linalg.eigvalsh(mat).min()),0.)
        U,s,V = np.linalg.svd(np.einsum("h,hij->ij",WEIGHT*DIRECTION,mat))
        W = U @ V
        # Angles lie in the sector of the input phases. Rotate before
        # diagonalizing so sine is one-to-one on the 120 degree arc.
        _,Q = np.linalg.eigh((np.exp(1j*np.pi/5)*W).imag)
        probs = np.einsum("ia,hij,ja->ha",Q,mat,Q)
        check(np.abs((WEIGHT*DIRECTION) @ probs).sum(),s.sum())
        laws.append(probs)
    law = np.hstack(laws)
    check(law.sum(axis=1),1.)
    return law


def compress(law,levels):
    # Optimal interval partition of ordered phases for chordal loss.
    order = np.argsort(np.angle((WEIGHT*DIRECTION) @ law))
    law = law[:,order]
    s = np.c_[np.zeros(5),np.cumsum(law,axis=1)]
    v = (WEIGHT*DIRECTION) @ s
    n = len(v)-1
    dp = np.r_[0.,np.full(n,-np.inf)]
    back = []
    reward = abs(v[:,None]-v[None,:])
    reward[np.triu_indices(n+1)] = -np.inf
    for _ in range(min(levels,n)):
        score_table = reward+dp
        back.append(score_table.argmax(axis=1))
        dp = score_table.max(axis=1)
    stops = [n]
    for path in reversed(back):
        stops.append(int(path[stops[-1]]))
    return np.diff(s[:,stops[::-1]],axis=1),order.tolist(),stops[::-1]


def one(n,m,degrees,limit,check):
    parts = sectors(n,m,degrees,check)
    c,ideal,nit = design(parts,n-m+1,limit)
    law = spectral(parts,c,check)
    check(score(law)["risk"],ideal)
    if m==n:
        check(law,parallel(n,degrees))
    out,order,cuts = compress(law,2**n)
    check(out.sum(axis=1),1.)
    check(max(0.,ideal-score(out)["risk"]),0.)
    if out.min()<-1e-14:
        raise ArithmeticError("negative probability")
    bits = (out.shape[1]-1).bit_length()
    return dict(**score(out),m=m,c=c.tolist(),bits=bits,peak=3*n+bits,ideal=ideal,
                nit=nit,labels=law.shape[1],law=out.tolist(),order=order,cuts=cuts)


def evaluate(cfg):
    errors = []
    def check(x,y):
        errors.append(float(np.max(abs(np.asarray(x)-y))))
    rows = []
    for n in cfg["budgets"]:
        options = [one(n,m,cfg["direction"],cfg["maxiter"],check) for m in range(n+1)]
        win = min(options,key=lambda r:r["risk"])
        check(max(0,win["peak"]-cfg["peak"],win["bits"]-n),0.)
        rows.append(dict(n=n,**win,options=[{k:x[k] for k in
                         ["m","c","risk","ideal","witness","nit"]} for x in options]))
    if not np.isfinite(errors).all():
        raise ArithmeticError("nonfinite")
    return dict(metrics=dict(max_error=max(errors),three_advantage=cfg["group3"]-rows[1]["risk"],
                             min_witness=min(row["witness"] for row in rows)),checks=len(errors),rows=rows)


if __name__ == "__main__":
    job=json.load(sys.stdin)
    if job["cell"]["id"]!="multiplicity":
        raise ValueError("cell")
    print(json.dumps(evaluate(job["settings"]),allow_nan=False))
