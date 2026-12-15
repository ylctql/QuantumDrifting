"""NATIVE-060. Group-separable calibration vs two-round coherent blocks."""
from fixed_frame_history import (np, json, sys, A,B,R,H,PRIOR,BASE,SCALE,pi,
                                 bayes, comb, binomials)
from pooled_angular_momentum import diagonal,kernel
from bounded_blocks import label_law, transition, convolve
from history_kernel_test import harmonics
from itertools import combinations
from functools import lru_cache
from math import lgamma


@lru_cache(None)
def gauss(m):
    return np.polynomial.legendre.leggauss(m)


def completeness(k, check):
    # The azimuthal grid kills all nonzero off-diagonals in the Dicke basis.
    z,w = gauss(k+1)
    p = (1+z)/2
    for i in range(2*k+1):
        check((2*k+1)/2*(w @ (p**i*(1-p)**(2*k-i)))*float(comb(2*k,i)),1.)
    angles = np.arange(2*k+1)*2*pi/(2*k+1)
    check(np.max(abs(np.exp(1j*np.outer(angles,np.arange(1,2*k+1))).mean(axis=0))),0.)


def integrate(k,n,check,extra=0):
    z, w = gauss(k+n//2+1+extra)
    wt = (2*k+1)*(w/2)*((1+z)/2)**(2*k)
    check(wt.sum(),1.)
    m = n//2+1+extra
    u = np.cos(pi*(np.arange(m)+.5)/m)
    p = (1+B*z[:,None]+A*np.sqrt(1-z*z)[:,None]*u)/2
    prob = wt @ binomials(n,p).reshape(len(z),m,n+1).mean(axis=1)
    check(prob.sum(),1.)
    return prob


def stage_curve(k,nmax,check):
    n = nmax-k
    h = integrate(k,n,check)
    out = [None]*k+[BASE]*(n+1)
    for j in range(n,-1,-1):
        out[k+j] = bayes([h,h[::-1]])
        if j in (16,64,128):
            check(h,integrate(k,j,check,4))
        if j:
            m = np.arange(j)
            h = ((j-m)*h[:-1]+(m+1)*h[1:])/j
    return out


def circuit(check):
    eye = np.eye(64)
    swap = {p:eye.reshape(*([2]*6),64).swapaxes(*p).reshape(64,64)
            for p in combinations(range(6),2)}
    joint = sum(swap.values())-3*eye
    pair = eye+swap[(0,1)]
    generator = (joint+2*eye-pair)/2
    check(generator, (sum(v for k,v in swap.items() if k!=(0,1))-2*eye)/2)
    ev,q = np.linalg.eigh(generator)
    check(ev,np.rint(ev))
    unitary = (q*np.exp(.5j*pi*ev)) @ q.T
    pieces = [np.linalg.matrix_power(unitary,k) for k in range(4)]
    states = np.array([np.kron(np.kron(r,r),np.diag([1.]+[0.]*15))
                       for r in (np.array([[1+z,A],[A,1-z]])/2 for z in [B,-B])])
    law = []
    mapping = [(0,2),(1,1),(1,3),(1,2)]
    for code,(j,L) in enumerate(mapping):
        amp = sum(np.exp(-.5j*pi*code*i)*piece for i,piece in enumerate(pieces))/4
        effect = amp.conj().T @ amp
        check(effect @ effect,effect)
        check((pair @ effect-j*(j+1)*effect)[:,::16],0.)
        check((joint @ effect-L*(L+1)*effect)[:,::16],0.)
        law.append(np.trace(states @ effect,axis1=1,axis2=2))
    check(np.array(law).T[:,[0,1,3,2]], label_law(2))
    return mapping


def exact_records(N, check):
    # Two copies per block. The one-round tail only occurs at N=1 here.
    if N%2 and N>1:
        raise ValueError("use even horizons or one")
    h = np.r_[H,0.,pi,.5,-.5]
    z = R*np.sin(h+pi/5)
    n = min(N,2)
    law = np.hstack([diagonal(n,j,z) @ kernel(n,j).T for j in range(n%2,n+1,2)])
    if N>1:
        m = N//2
        counts = np.array([(i,j,k,m-i-j-k) for i in range(m+1) for j in range(m+1-i)
                            for k in range(m+1-i-j)])
        lf = np.array([lgamma(i+1) for i in range(m+1)])
        law = np.exp(lf[m]-lf[counts].sum(axis=1)+np.log(law) @ counts.T)
    check(law.sum(axis=1),1.)
    actions = np.angle((PRIOR*np.exp(1j*H)) @ law[:2])
    field = law @ actions
    mat = np.column_stack([harmonics(k,H) for k in [4,9]])
    coeff = np.linalg.solve(mat,field[:2])
    check(mat@coeff,field[:2])
    return dict(n=N,risk=bayes(law[:2]),mean=field.tolist(),
                coefficient=coeff.tolist(),centered=abs(field[2]-field[3]))


def two_block_curve(cfg,check):
    dx,extent = cfg["step_grid"],cfg["extent"]
    n = int(round(extent/dx))
    grid = dx*np.arange(-n,n+1)
    d = 2*np.cosh(grid/2)
    v = 3/(d+np.sqrt(d*d-3))
    start = np.log(PRIOR[0]/PRIOR[1])
    root = SCALE*np.sqrt(PRIOR.prod())
    trans = {j:transition(label_law(j)) for j in (1,2)}
    values = [BASE]
    for t in range(1,cfg["max_n"]+1):
        w,x = trans[1 if t%2 else 2]
        values.append(root*(w @ np.interp(start+x,grid,v)))
        if not t%2:
            v = convolve(v,w,x,dx)
    error = root*((cfg["max_n"]+1)//2)*(dx**2/16+3*np.exp(-extent/2))+1e-12
    return np.array(values),error


def evaluate(cfg):
    err = []
    def check(a,b):
        err.append(float(np.max(np.abs(np.asarray(a)-b))))
    N = cfg["max_n"]
    table = {}
    for k in cfg["stages"]:
        check(max(0,((k+1)*(2*k+1)-1).bit_length()-k),0.)
        completeness(k,check)
        table[k] = stage_curve(k,N,check)
    mapping = circuit(check)
    exact = [exact_records(i,check) for i in cfg["budgets"]]
    two,eps = two_block_curve(cfg,check)
    for row in exact:
        check(max(0.,abs(row["risk"]-two[row["n"]])-eps),0.)
    all_rows = []
    for n in range(1,N+1):
        choices = [(BASE,0)]+[(v[n],k) for k,v in table.items() if k<=n]
        stage, k = min(choices)
        bits = ((n+1)*(2*n+1)-1).bit_length()+n.bit_length()
        batch = None
        if bits<=n:
            h = integrate(n,n,check)
            if n in cfg["budgets"]:
                completeness(n,check)
                check(h,integrate(n,n,check,3))
            batch = bayes([h,h[::-1]])
        all_rows.append(dict(n=n,stage=stage,k=k,batch=batch,bits=bits if batch else None,two=two[n]))
    comparisons = {}
    for strategy in ("stage","batch"):
        gaps = [(r["n"],r["two"]-eps-r[strategy]) for r in all_rows if r[strategy] is not None]
        hits = [i for i,g in gaps if g>1.e-7]
        comparisons[strategy] = dict(first=min(hits) if hits else None, count=len(hits),
                                      largest=max(g for i,g in gaps))
    if not np.isfinite(err).all():
        raise ArithmeticError("nonfinite residuals")
    return dict(metrics=dict(max_error=max(err),reversal=max(t["largest"] for t in comparisons.values())),
                checks=len(err), two_error=eps,comparisons=comparisons,mapping=mapping,
                exact=exact,rows=all_rows)


if __name__ == "__main__":
    job = json.load(sys.stdin)
    if job["cell"]["id"] != "calibration":
        raise ValueError("unknown cell")
    print(json.dumps(evaluate(job["settings"]),allow_nan=False))
