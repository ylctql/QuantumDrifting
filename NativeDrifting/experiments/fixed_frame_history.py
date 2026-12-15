"""NATIVE-055. Finite histories under one fixed Haar frame and fixed target."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

from collections import Counter
from itertools import product
from math import comb, pi, sqrt
import json
import sys
import numpy as np

H = np.radians([24., -96.])
PRIOR = np.array([-np.sin(H[1]), np.sin(H[0])])
PRIOR /= PRIOR.sum()
R = .2
SCALE = R**2/2
A, B = .1, np.sqrt(.03)
SIGNS = np.array([1., -1.])
BASE = float(SCALE*(1-PRIOR @ np.cos(H)))


def risk(pos, neg):
    """Bayes risk of a record with joint masses including the prior."""
    t = pos+neg
    d = np.sqrt(np.maximum(t*t-3*pos*neg, 0.))
    return SCALE*np.divide(3*pos*neg, t+d, where=t>0, out=np.zeros_like(t))


def bayes(law):
    return float(risk(PRIOR[0]*law[0], PRIOR[1]*law[1]).sum())


def step_law(h, beta, divisor=3):
    return (1-R*np.sin(beta+h))/divisor


def channel(n, single, initial=None):
    # Compute all budgets with the same i.i.d. channel.
    hist = np.ones((2, 1)) if initial is None else initial
    out = [bayes(hist)]
    for _ in range(n):
        res = np.zeros((2, hist.shape[1]+1))
        res[:, 1:] = single[:,None]*hist
        res[:, :-1] += (1-single[:,None])*hist
        hist = res
        out.append(bayes(hist))
    return np.array(out)


def envelope(n, divisor, relax):
    # Under the midpoint measure the two signed scores are +x and -y.
    j = divisor-1
    x = B/np.sqrt(1-A*A) if relax else B
    y = B/np.sqrt(j*j-A*A) if relax else B/j
    d, t = y/(x+y), x/(x+y)
    a = 2*np.arctanh(x)
    b = 2*np.arctanh(y)
    l = np.arange(-n,n+1)
    odds = np.log(PRIOR[0]/PRIOR[1])+l[:,None]*a+l[None,:]*b
    w = 2*np.cosh(odds/2)
    v = 3*SCALE*np.sqrt(PRIOR.prod())/(w+np.sqrt(w*w-3))
    # Homogeneous value divided by the geometric mean of current masses.
    sd, st = d*np.sqrt(1-x*x), t*np.sqrt(1-y*y)
    values = [v[n,n]]
    for i in range(1, n+1):
        v = np.minimum(sd*v[2:,1:-1]+st*v[1:-1,:-2], sd*v[:-2,1:-1]+st*v[1:-1,2:])
        values.append(v[n-i,n-i])
    return np.array(values)


def direct(n, div, prior):
    if not n:
        return float(risk(*prior))
    def after(z):
        p = (1+z*B*SIGNS)/div
        return direct(n-1, div, prior*p)+direct(n-1, div, prior*(1-p))
    return min(after(1),after(-1))


def follow(n, beta, step, check):
    # At time i the current q only depends on the number of hits.
    p0 = step_law(0., beta)
    law = np.ones((2, 1))
    actual, redecide = [BASE], [BASE]
    for i in range(n):
        q = step*(i*p0-np.arange(i+1))
        p = step_law(H[:,None]-q, beta)
        out = np.zeros((2,i+2))
        out[:,1:] = law*p
        out[:,:-1] += law*(1-p)
        law = out
        check(law.sum(axis=1), 1.)
        q = step*((i+1)*p0-np.arange(i+2))
        loss = SCALE*(1-np.cos(H[:,None]-q))
        actual.append(float(PRIOR @ (law*loss).sum(axis=1)))
        redecide.append(bayes(law))
        if i < 6:
            full = np.zeros_like(law)
            for bits in product([0, 1], repeat=i+1):
                score = np.ones(2)
                angle = 0.
                for y in bits:
                    py = step_law(H-angle,beta)
                    score *= py if y else 1-py
                    angle += step*(p0-y)
                full[:,sum(bits)] += score
            check(full,law)
    return np.array(actual), np.array(redecide)


def orbit_weights(k, z, dense):
    # Condition on the observed Cartesian counts. Average the calibration
    # likelihood at fixed z = true signal axis dot chosen laboratory axis.
    mult = Counter(tuple(sorted(abs(2*j-k) for j in rec))
                   for rec in product(range(k+1), repeat=3))
    m = 3*k+1+dense
    phi = np.arange(m)*2*pi/m
    perp = np.sqrt(1-z*z)[:,None,None]
    g = []
    for rec, count in mult.items():
        a = (np.array(rec)+k)//2
        e = np.array(rec,dtype=float)
        if not np.any(e):
            e[2] = 1.
        e /= np.linalg.norm(e)
        f = np.cross(e, np.eye(3)[np.argmin(abs(e))])
        f /= np.linalg.norm(f)
        u = np.cos(phi)[:,None]*f+np.sin(phi)[:,None]*np.cross(e,f)
        y = z[:,None,None]*e+perp*u
        p = np.clip((1+y)/2, 0., 1.)
        like = np.ones(p.shape[:2])
        for j, h in enumerate(a):
            like *= comb(k, int(h))*p[:,:,j]**h*(1-p[:,:,j])**(k-h)
        g.append(count*like.mean(axis=1))
    return np.array(g)


def binomials(n, p):
    # Generate the row from the mode in both directions to avoid underflow.
    p = p.ravel()
    out = np.empty((len(p), n+1))
    m = n//2
    out[:,m] = float(comb(n,m))*p**m*(1-p)**(n-m)
    odds = p/(1-p)
    for i in range(m,0,-1):
        out[:,i-1] = out[:,i]*i/((n-i+1)*odds)
    for i in range(m,n):
        out[:,i+1] = out[:,i]*odds*(n-i)/(i+1)
    return out


def local(n, k, check, dense=0):
    # All probabilities are integrated jointly, with a common rotation in
    # calibration and training. The second hidden axis is uniform in y-perp.
    used = 3*k
    remaining = n-used
    z, weights = np.polynomial.legendre.leggauss(n//2+1+dense)
    cal = orbit_weights(k,z,dense)*(weights/2)
    check(cal.sum(),1.)
    phi_n = remaining//2+1+dense
    cosine = np.cos(pi*(np.arange(phi_n)+.5)/phi_n)
    nuisance = np.sqrt(1-z*z)[:,None]*cosine
    p = (1+B*z[:,None]+A*nuisance)/2
    bank = binomials(remaining,p).reshape(len(z),phi_n,-1).mean(axis=1)
    check(bank.sum(axis=1),1.)
    h = cal @ bank
    check(h.sum(),1.)
    # Negating the nuisance projection and reversing the count yields
    # the other sign. Check directly at a small quadrature order.
    if n <= 32:
        neg = (1-B*z[:,None]+A*nuisance)/2
        hminus = cal @ binomials(remaining,neg).reshape(len(z),phi_n,-1).mean(axis=1)
        check(hminus,h[:,::-1])
    out = np.full(n+1, np.inf)
    for j in range(remaining,-1,-1):
        out[used+j] = bayes([h,h[:,::-1]])
        if j:
            hits = np.arange(j)
            h = (h[:,:-1]*(j-hits)+h[:,1:]*(hits+1))/j
    check(out[used],BASE)
    check(max(0., np.diff(out[used:]).max(initial=0.)),0.)
    return out


def evaluate(cfg):
    errors = []
    def check(a,b):
        errors.append(float(np.max(np.abs(np.asarray(a)-b))))
    n, beta, step = cfg["max_n"], cfg["beta"], cfg["step"]
    curves = {}
    curves["original"], curves["count_policy"] = follow(n, beta, step, check)
    check(BASE-curves["original"][1], .00009019029855167685)
    for name, div in [("st",4), ("coherent",3)]:
        lo = envelope(n,div,True)
        hi = envelope(n,div,False)
        iid = channel(n,(1-B*SIGNS)/div)
        check(max(0.,np.max(lo-hi),np.max(hi-iid)),0.)
        for j in range(6):
            check(direct(j,div,PRIOR),hi[j])
        curves[name+"_lower"] = lo
        curves[name+"_adaptive"] = hi
        curves[name+"_fixed"] = iid
    check(BASE-curves["coherent_fixed"][1],.00009054304752466324)
    check(max(0.,np.max(curves["coherent_lower"]-curves["original"])),0.)
    curves["axis_given"] = channel(n,(1+B*SIGNS)/2)
    ks = cfg["calibration"]
    bank = []
    for k in ks:
        row = local(n,k,check)
        small = 32
        other = local(small,k,check,dense=5)
        check(row[3*k:small+1],other[3*k:])
        bank.append(row)
    tab = np.array(bank)
    best = np.minimum(BASE,tab.min(axis=0))
    which = np.where(best < BASE-1.e-13, np.array(ks)[tab.argmin(axis=0)],0)
    curves["local"] = best
    curves["local_k3"] = np.minimum(BASE,tab[ks.index(3)])
    curves["reset_axis"] = np.full(n+1,BASE)
    for series in curves.values():
        check(min(0., series.min()), 0.)
    def compare(a,b):
        diff = curves[b]-curves[a]
        hits = np.flatnonzero(diff > 1e-7)
        return dict(first=int(hits[0]) if hits.size else None,
                    count=int(hits.size), maximum=float(diff.max()))
    pairs = [("local","coherent_lower"),("local_k3","coherent_lower"),
             ("local","st_lower"),("st_adaptive","original"),
             ("local","original"),("coherent_adaptive","st_lower")]
    summary = {a+"_beats_"+b:compare(a,b) for a,b in pairs}
    targets = {}
    for threshold in cfg["targets"]:
        hits = {}
        for name, y in curves.items():
            idx = np.flatnonzero(y <= threshold)
            hits[name] = int(idx[0]) if len(idx) else None
        targets[str(threshold)] = hits
    if not np.isfinite(errors).all():
        raise ArithmeticError("nonfinite residuals")
    return dict(metrics=dict(max_error=max(errors),local_over_adaptive=float(
                    np.max(curves["coherent_lower"]-best))),checks=len(errors),
                initial=BASE,curves={k:v.tolist() for k,v in curves.items()}, k=which.tolist(),
                local_allocations={str(k):tab[i,3*k:].tolist() for i,k in enumerate(ks)},
                comparisons=summary,targets=targets)


if __name__ == "__main__":
    job = json.load(sys.stdin)
    if job["cell"]["id"] != "history":
        raise ValueError("unknown cell")
    print(json.dumps(evaluate(job["settings"]),allow_nan=False))
