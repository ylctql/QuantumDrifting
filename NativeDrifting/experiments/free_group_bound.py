"""NATIVE-062. Bound the full classical transcript of any grouped protocol."""
from fixed_frame_history import np, SCALE, R, H, PRIOR, json, sys, pi, comb
from pooled_angular_momentum import kernel, diagonal
from scipy.optimize import minimize_scalar

PHASE = np.r_[H,0.,np.deg2rad([12.,-12.])]
WEIGHT = np.r_[.7*PRIOR,.1,.1,.1]
DIRECTION = np.exp(1j*PHASE)
BLIND = float(SCALE*(1-WEIGHT @ np.cos(PHASE)))


def score(law):
    v = (WEIGHT*DIRECTION) @ law
    actions = np.angle(v)
    mean = law @ actions
    return dict(risk=float(SCALE*(1-np.abs(v).sum())),mean=mean.tolist(),
                witness=float(abs(mean[2]-(mean[3]+mean[4])/2)))


def parallel(n,degrees):
    z = R*np.cos(PHASE-np.deg2rad(degrees))
    return np.hstack([diagonal(n,k,z) @ kernel(n,k).T for k in range(n%2,n+1,2)])


def choices(n,check):
    angles = np.arange(360)
    z = R*np.cos(PHASE[None,:]-np.deg2rad(angles)[:,None])
    law = np.hstack([diagonal(n,k,z) @ kernel(n,k).T for k in range(n%2,n+1,2)])
    law = law.reshape(len(angles),5,-1)
    check(law.sum(axis=2),1.)
    values = np.abs((WEIGHT*DIRECTION) @ law).sum(axis=1)
    best = int(np.argmax(values))
    check(law[best],parallel(n,best))
    rec = score(law[best])
    check(rec["risk"],SCALE*(1-values[best]))
    bits = (law.shape[-1]-1).bit_length()
    return dict(**rec,beta=best,old=score(law[54])["risk"],bits=bits,peak=3*n+bits)


def spin(n,twoj):
    d = twoj+1
    l = (n-twoj)//2
    copies = comb(n,l)-(comb(n,l-1) if l else 0)
    m = np.arange(d)-twoj/2
    plus = np.diag(np.sqrt(np.arange(1,d)*np.arange(d-1,0,-1)),k=-1)
    J = np.array([(plus+plus.T)/2,(plus-plus.T)/(2j),np.diag(m)])
    base = ((1-R*R)/4)**l*copies*((1-R)/2)**(twoj/2-m)*((1+R)/2)**(twoj/2+m)
    states = []
    for h in PHASE:
        a,U = np.linalg.eigh(np.cos(h)*J[0]+np.sin(h)*J[1])
        states.append((U*base) @ U.conj().T)
    return np.array(states),J


def cap(p,q,x,y):
    # pXY+q sqrt(1-X^2)sqrt(1-Y^2) on [0,x]*[0,y].
    def edge(a,b):
        va = p*a
        vb = q*np.sqrt(np.maximum(0.,1-a*a))
        length = np.hypot(va,vb)
        return np.where(va<=b*length,length,va*b+vb*np.sqrt(np.maximum(0.,1-b*b)))
    return np.where(p<=q,q,np.maximum(edge(x,y),edge(y,x)))


def upper(n,k,angles,bins,check):
    state,J = spin(n,k)
    d = k+1
    weight = np.trace(state[0]).real
    check(np.trace(state,axis1=1,axis2=2),weight)
    check(state[:,0,0],diagonal(n,k,R*0*PHASE)[:,0])
    if k==0:
        return dict(twoj=k,gain=0.,weight=weight)
    ang = (np.arange(angles)+.5)*2*pi/angles
    diff = np.cos(ang[:,None]-PHASE)/np.cos(pi/angles)-np.cos(PHASE)
    pay = np.einsum("ah,hij->aij",diff*WEIGHT,state)
    scalar = np.trace(pay,axis1=1,axis2=2).real/d
    centered = pay-scalar[:,None,None]*np.eye(d)
    norm = np.trace(J[2] @ J[2]).real
    vec = np.einsum("aij,kji->ak",centered,J).real/norm
    lo = np.einsum("ak,kij->aij",vec,J)
    hi = centered-lo
    check(np.einsum("aij,kji->ak",hi,J),0.)
    p = np.linalg.norm(lo,axis=(1,2))[:,None]/np.sqrt(3)
    q = np.linalg.norm(hi,axis=(1,2))[:,None]/np.sqrt(5)
    left = np.arange(bins)/bins
    right = left+1/bins
    m = np.clip(.5,left,right)
    s = np.sqrt(m*(1-m))
    y = np.sqrt(3)*s[None,:]
    ranks = []
    for r in range(1,d):
        residual = np.sqrt(r-r*r/d)
        x = min(1.,r*(d-r)/(2*np.sqrt(norm)*residual))
        high = s*residual*cap(p,q,x,y)
        # The complete angle maximum is taken at each endpoint of the
        # interval for the remaining linear part; s has already been relaxed.
        for end in (left,right):
            ranks.append((r*end,(high+scalar[:,None]*r*end).max(axis=0)))
    ranks.append((np.array([0.,d]),np.array([0.,d*max(scalar)])))
    mass,profit = [np.concatenate(items) for items in zip(*ranks)]
    def cost(price):
        return d*price+(2**n)*np.max(profit-price*mass)
    result = minimize_scalar(cost,method="bounded",bounds=(-1.,1.),options={"xatol":1e-14})
    return dict(twoj=k,gain=float(SCALE*cost(result.x)),price=float(result.x),weight=float(weight))


def evaluate(cfg):
    errors = []
    def check(x,y):
        errors.append(float(np.max(abs(np.asarray(x)-y))))
    check(WEIGHT @ np.sin(PHASE),0.)
    rows = []
    for n in cfg["budgets"]:
        best = choices(n,check)
        check(max(0,best["peak"]-cfg["peak"],best["bits"]-n),0.)
        blocks = [upper(n,j,cfg["angles"],cfg["mass_bins"],check) for j in range(n%2,n+1,2)]
        check(sum(item["weight"] for item in blocks),1.)
        gain = sum(item["gain"] for item in blocks)+cfg["margin"]
        rows.append(dict(n=n,**best,blocks=blocks,group_gain=gain,
                         group_bound=BLIND-gain,gap=BLIND-best["risk"]-gain))
    if not np.isfinite(errors).all():
        raise ArithmeticError("nonfinite")
    return dict(metrics=dict(max_error=max(errors),n2_gap=rows[0]["gap"],
                             min_witness=min(row["witness"] for row in rows)),
                blind=BLIND,checks=len(errors),rows=rows)


if __name__ == "__main__":
    job = json.load(sys.stdin)
    if job["cell"]["id"]!="frame":
        raise ValueError("cell")
    print(json.dumps(evaluate(job["settings"]),allow_nan=False))
