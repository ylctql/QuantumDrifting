"""NATIVE-057: ideal pooled measurement of j_T and J_all on parallel inputs."""
from fixed_frame_history import (np, json, sys, sqrt, comb, A, B, R, SIGNS, H, PRIOR, BASE,
                                 bayes, channel, local)
from math import lgamma


def kernel(N, n):
    """Highest-weight 2N references, n=2j, columns i=j+m, rows l=L-N+j."""
    lf = np.array([lgamma(v+1) for v in range(3*N+3)])
    l = np.arange(n+1)[:,None]
    i = np.arange(n+1)[None,:]
    logc = (np.log(2*N-n+2*l+1)+lf[l]+lf[2*N]+lf[n-i]+lf[2*N-n+l+i]
            -lf[2*N+l+1]-lf[n-l]-lf[i]-lf[2*N-n+l]-lf[np.maximum(l-i,0)])
    return np.where(l>=i, np.exp(logc), 0.)


def diagonal(N, n, z, length=R):
    """Restricted density on Sym^n times det(rho)^k and irrep multiplicity."""
    z = np.asarray(z).ravel()
    p, q = (1+z)/2, (1-z)/2
    v = np.maximum(0.,(length**2-z**2)/4)/(p*q)
    k = (N-n)//2
    mult = comb(N,k)-(comb(N,k-1) if k else 0)
    i = np.arange(n+1)
    z0 = float(mult)*((1-length**2)/4)**k * p[:,None]**i * q[:,None]**(n-i)
    # Consecutive binomial coefficients in the diagonal-element sum.
    result = z0.copy()
    term = z0.copy()
    for j in range(1,n//2+1):
        term *= v[:,None]*(((i-j+1)*(n-i-j+1))/j**2)
        result += term
    return result


def full_checks(N, check):
    # All physical input columns have student bits zero. Independently apply
    # J^2 spectral filters to the embedded 2^N-dimensional teacher basis.
    size = 2**(3*N)
    columns = np.eye(size)[:,::2**(2*N)]
    def total(k):
        p = (k*(4-k)/4)*np.eye(size)
        for a in range(k):
            for b in range(a):
                p += np.eye(size).reshape(*([2]*(3*N)),size).swapaxes(a,b).reshape(size,size)
        return p
    def select(k, operator, x, twoj):
        for h in range(k%2,k+1,2):
            if h != twoj:
                x = (4*operator @ x-h*(h+2)*x)/(twoj*(twoj+2)-h*(h+2))
        return x
    jt, joint = total(N), total(3*N)
    states = []
    for z in B*SIGNS:
        r = np.array([[1+z,A],[A,1-z]])/2
        m = r
        for _ in range(N-1):
            m = np.kron(m,r)
        states.append(m)
    for n in range(N%2,N+1,2):
        block = select(N,jt,columns,n)
        probs = diagonal(N,n,B*SIGNS) @ kernel(N,n).T
        for l in range(n+1):
            projected = select(3*N,joint,block,2*N-n+2*l)
            check(np.trace(states @ (projected.T @ projected),axis1=1,axis2=2),probs[:,l])


def pooled(N, check):
    parts = []
    for n in range(N%2,N+1,2):
        mat = kernel(N,n)
        check(mat.sum(axis=0),1.)
        weights = diagonal(N,n,B*SIGNS)
        check(weights[0],weights[1,::-1])
        block = weights @ mat.T
        check(min(0.,block.min()),0.)
        parts.append(block)
    law = np.hstack(parts)
    check(law.sum(axis=1),1.)
    outcomes = (N//2+1)*((N+1)//2+1)
    check(law.shape[1],outcomes)
    bits = (outcomes-1).bit_length()
    check(max(0,bits-N),0.)
    # Use differences of posterior odds scaled by the sum of the odds.
    # This does not round nearly certain posteriors to one at large N.
    w = PRIOR[:,None]*parts[-1]
    a, b = w[0,-1]*w[1,:-1], w[1,-1]*w[0,:-1]
    if min(a.min(),b.min())<=0.:
        raise ArithmeticError("underflow")
    contrast = (a-b)/(a+b)
    gap = (a-b)/(w[:,-1].sum()*w[:,:-1].sum(axis=0))
    return dict(n=N, risk=bayes(law),bits=bits, labels=outcomes,
                odds_contrast=float(contrast.min()),posterior_gap=float(gap.min()),
                extreme_gap=float(gap[0]))


def evaluate(cfg):
    errors = []
    def check(a,b):
        errors.append(float(np.max(np.abs(np.asarray(a)-b))))
    for n in (1,2,3):
        full_checks(n,check)
    max_n = max(cfg["budgets"])
    sep = np.minimum(BASE,np.min([local(max_n,k,check) for k in cfg["calibration"]],axis=0))
    fixed = channel(max_n,(1-B*SIGNS)/3)
    rows = []
    for n in cfg["budgets"]:
        row = pooled(n,check)
        row.update(local=sep[n], fixed=fixed[n], advantage=sep[n]-row["risk"])
        check(max(0.,row["risk"]-min(sep[n],fixed[n])),0.)
        rows.append(row)
    check(BASE-rows[0]["risk"],.00009054304752466324)
    get = {r["n"]:r for r in rows}
    if not np.isfinite(errors).all():
        raise ValueError("nonfinite residuals")
    return dict(metrics=dict(max_error=max(errors),gap64=get[64]["advantage"],
                             gap160=get[160]["advantage"],
                             min_posterior_gap=min(r["odds_contrast"] for r in rows)),
                checks=len(errors), rows=rows)


if __name__ == "__main__":
    job = json.load(sys.stdin)
    if job["cell"]["id"] != "pooled":
        raise ValueError("unknown cell")
    print(json.dumps(evaluate(job["settings"]), allow_nan=False))
