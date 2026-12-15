"""NATIVE-065. Compressed spin streams, exact repeated counts, Chernoff rates."""
from free_group_bound import np,pi,json,sys,PHASE,R,SCALE,WEIGHT,DIRECTION,score
from fixed_frame_history import binomials
from spin_program import sectors,spectral,compress
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from itertools import combinations,combinations_with_replacement,islice


def program(b,check):
    l = np.arange(1,b+1)
    off = l/np.sqrt((2*l-1)*(2*l+1))
    v,V = np.linalg.eigh(np.diag(off,1)+np.diag(off,-1))
    c = abs(V[:,-1])
    check(np.linalg.norm(c),1.)
    check(np.polynomial.legendre.legval(v[-1],np.r_[np.zeros(b+1),1.]),0.)
    return c,v[-1]


def grouped(b,degrees,c,check,extra=0):
    # Haar-random grid orientation is independently refreshed each block.
    z,w = np.polynomial.legendre.leggauss(b+b//2+1+extra)
    density = np.polynomial.legendre.legval(z,c*np.sqrt(2*np.arange(b+1)+1))**2
    weight = density*w/2
    check(weight.sum(),1.)
    m = b//2+1+extra
    u = np.cos(pi*(np.arange(m)+.5)/m)
    v = np.sqrt(1-z*z)[:,None]*u
    rows = []
    for x in R*np.cos(PHASE-np.deg2rad(degrees)):
        p = (1+x*z[:,None]+np.sqrt(max(0.,R**2-x*x))*v)/2
        dist = weight @ binomials(b,p).reshape(len(z),m,b+1).mean(axis=1)
        check(dist @ np.arange(b+1),b*(1+x*(weight @ z))/2)
        rows.append(dist)
    return np.array(rows)


def rates(law,b):
    if law.min()<=0:
        raise ArithmeticError("loss of support")
    result = []
    for i,j in combinations(range(len(law)),2):
        p,q = law[[i,j]]
        def coefficient(t):
            return (p**t @ q**(1-t))
        opt = minimize_scalar(coefficient,bounds=(0,1),method="bounded",options={"xatol":1.e-12})
        result.append(dict(pair=[i,j],rate=float(-np.log(opt.fun)/b),s=float(opt.x)))
    return min(result,key=lambda r:r["rate"])


def counts(size,D,chunk):
    # Enumerate all weak compositions using sorted outcome indices.
    stream = combinations_with_replacement(range(D),size)
    lf = gammaln(np.arange(size+1)+1.)
    offset = np.arange(chunk)[:,None]*D
    while True:
        idx = np.array(list(islice(stream,chunk)),dtype=np.int32)
        if not idx.size:
            break
        c = np.bincount((idx+offset[:len(idx)]).ravel(),minlength=len(idx)*D).reshape(len(idx),D)
        yield c,lf[size]-lf[c].sum(axis=1)


def repeated(law,size,chunk,check):
    # Stacked protocols on the same outcome alphabet share the histogram.
    K,H,D = law.shape
    mat = np.log(law.reshape(K*H,D))
    prob = np.zeros((K,H))
    field = np.zeros_like(prob)
    utility = np.zeros(K)
    records = 0
    for c,logmult in counts(size,D,chunk):
        z = np.exp(mat @ c.T+logmult).reshape(K,H,-1)
        records += len(c)
        prob += z.sum(axis=2)
        v = (WEIGHT*DIRECTION) @ z
        utility += np.abs(v).sum(axis=1)
        field += np.einsum("khi,ki->kh",z,np.angle(v))
    check(prob,1.)
    risk = SCALE*(1-utility)
    if size==1:
        for i in range(K):
            check(risk[i],score(law[i])["risk"])
            check(field[i],score(law[i])["mean"])
    return [dict(risk=float(x),witness=float(abs(y[2]-(y[3]+y[4])/2)),
                 mean=y.tolist(),histograms=records) for x,y in zip(risk,field)]


def storage(b,peak,check):
    w = b.bit_length()
    teacher = lambda n: ((n//2+1)*((n+1)//2+1)-1).bit_length()
    # Emit a single student, compress it immediately. Teacher arrives last in a round.
    path = []
    for i in range(1,b+1):
        for pos in (2*i-1,2*i):
            before = 2*w if pos==1 else 3*w
            path.append(dict(phase="emit",i=pos,peak=before+1+teacher(i-1)))
        path.append(dict(phase="teacher",i=i,peak=3*w+max(teacher(i-1)+1,teacher(i)+1)))
    group = ((b+1)*(2*b+1)-1).bit_length()
    check(max(0,group+w-b),0)
    check(max(0,2*w+teacher(b)+5-peak,group+teacher(b)-peak),0)
    check(max(0,max(s["peak"] for s in path)-peak),0)
    return dict(student=w,teacher=teacher(b),direction=group,teacher_count=w,
                common=max(s["peak"] for s in path),joint32=2*w+teacher(b)+5)


def evaluate(cfg):
    errors = []
    def check(x,y):
        errors.append(float(np.max(abs(np.asarray(x)-y))))
    b = cfg["b"]
    mem = storage(b,cfg["peak"],check)
    c,alignment = program(b,check)
    channels = []
    def add(name,depth,degrees,law,bits):
        check(law.sum(axis=1),1.)
        check(max(0,bits-depth),0.)
        channels.append(dict(method=name,depth=depth,angle=degrees,law=law.tolist(),
                             reads=bits,**rates(law,depth)))
    for angle in cfg["angles"]:
        law = grouped(b,angle,c,check)
        check(grouped(b,angle,c,check,3),law)
        add("group15",b,angle,law,mem["direction"]+mem["teacher_count"])
        parts = sectors(b,0,angle,check)
        full = spectral(parts,c,check)
        for bits in (4,5):
            out,_,_ = compress(full,2**bits)
            add("joint15" if bits==4 else "joint15_32",b,angle,out,bits)
    for rec in cfg["small"]:
        n = rec["n"]
        for angle in cfg["angles"]:
            parts = sectors(n,0,angle,check)
            full = spectral(parts,np.array(rec["c"]),check)
            law,_,_ = compress(full,2**n)
            if angle==52:
                check(score(law)["risk"],rec["risk"])
            add("joint"+str(n),n,angle,law,n)
    records = []
    for methods,steps in [(("joint15","group15"),cfg["blocks"]),(("joint3",),4),(("joint5",),1)]:
        selected = [x for x in channels if x["method"] in methods]
        laws = np.array([x["law"] for x in selected])
        for i in range(1,steps+1):
            N = b*i
            size = N//selected[0]["depth"]
            entries = repeated(laws,size,cfg["chunk"],check)
            for ch,row in zip(selected,entries):
                records.append(dict(n=N,method=ch["method"],angle=ch["angle"],bits=ch["reads"]*size,**row))
    def best(name,n):
        return min(x["risk"] for x in records if x["method"]==name and x["n"]==n)
    gaps = [best("joint3",i*b)-best("group15",i*b) for i in range(1,5)]
    if not np.isfinite(errors).all():
        raise ArithmeticError("nonfinite")
    return dict(metrics=dict(max_error=max(errors),group_reversal=max(gaps)),checks=len(errors),
                storage=mem,c=c.tolist(),alignment=float(alignment),channels=channels,rows=records)


if __name__ == "__main__":
    job=json.load(sys.stdin)
    if job["cell"]["id"]!="stream":
        raise ValueError("cell")
    print(json.dumps(evaluate(job["settings"]),allow_nan=False))
