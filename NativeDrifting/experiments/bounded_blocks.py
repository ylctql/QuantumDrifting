"""NATIVE-059. Fixed-size blocks of (j_T,J) with a classical log-likelihood."""
from fixed_frame_history import (np, json, sys, SIGNS, B, SCALE, BASE, PRIOR,
                                 local, envelope, bayes)
from pooled_angular_momentum import diagonal, kernel


def label_law(n):
    return np.hstack([diagonal(n,j,B*SIGNS) @ kernel(n,j).T
                      for j in range(n%2,n+1,2)])


def transition(law):
    return np.sqrt(law.prod(axis=0)), np.log(law[0]/law[1])


def convolve(bank, weights, shifts, spacing):
    # Linear interpolation is translation invariant on the interior.
    steps = {}
    for w,x in zip(weights,shifts/spacing):
        j = int(np.floor(x))
        steps[j] = steps.get(j,0.)+w*(1-(x-j))
        steps[j+1] = steps.get(j+1,0.)+w*(x-j)
    out = np.zeros_like(bank)
    for j,c in steps.items():
        if j>0:
            out[:-j] += c*bank[j:]
        elif j<0:
            out[-j:] += c*bank[:j]
        else:
            out += c*bank
    return out


def evaluate(cfg):
    errors = []
    def check(a,b):
        errors.append(float(np.max(np.abs(np.asarray(a)-b))))
    n = cfg["limit"]
    width = cfg["spacing"]
    half = int(round(cfg["extent"]/width))
    grid = np.arange(-half,half+1)*width
    prior_log = np.log(PRIOR[0]/PRIOR[1])
    root = np.sqrt(PRIOR.prod())
    d = 2*np.cosh(grid/2)
    initial = 3/(d+np.sqrt(d*d-3))
    # |w''| <= 1/2. Values beyond the truncation obey 3*exp(-abs(ell)/2).
    single = width**2/16+3*np.exp(-half*width/2)
    sol = {i:label_law(i) for i in range(1,max(cfg["blocks"])+1)}
    trans = {i:transition(m) for i,m in sol.items()}
    for i,law in sol.items():
        check(law.sum(axis=1),1.)
        wt, shift = trans[i]
        check([wt@np.exp(shift/2),wt@np.exp(-shift/2)],1.)
        check(max(0.,wt.sum()-1),0.)
    calibration = np.minimum(BASE,np.min([local(n,k,check) for k in range(1,10)],axis=0))
    st = envelope(n,4,True)
    rows = {}
    floors = []
    for block in cfg["blocks"]:
        v = initial.copy()
        curve = [BASE]
        bounds = [0.]
        reads = [0]
        for j in range(1,n+1):
            copies, tail = divmod(j-1,block)
            tail += 1
            w,x = trans[tail]
            val = SCALE*root*(w @ np.interp(prior_log+x,grid,v,left=0.,right=0.))
            error = SCALE*root*(copies+1)*single+1e-12
            bits = copies*(sol[block].shape[1]-1).bit_length()+(sol[tail].shape[1]-1).bit_length()
            check(max(0,bits-j),0.)
            if j <= block:
                check(max(0., abs(bayes(sol[j])-val)-error),0.)
            if j <= 10:
                check(max(0.,bayes(sol[j])-val-error),0.)
            if j == 2*block:
                raw = sol[block]
                check(max(0.,abs(bayes(raw[:,:,None]*raw[:,None,:])-val)-error),0.)
            if tail == block and j < n:
                v = convolve(v,*trans[block],width)
            curve.append(val)
            bounds.append(error)
            reads.append(bits)
        upper = np.array(curve)+bounds
        diff = (np.minimum(calibration,st)-upper)[1:]
        floor = float(diff.min())
        floors.append(floor)
        targets = {}
        for t in cfg["targets"]:
            ix = np.flatnonzero(upper<=t)
            targets[str(t)] = [int(ix[0]),reads[ix[0]]] if ix.size else None
        rows[str(block)] = dict(curve=curve,bounds=bounds,reads=reads,targets=targets,
                                floor=floor, worst_n=int(np.argmin(diff))+1,
                                first_unproven=next((i+1 for i,u in enumerate(diff) if u<1e-7),None))
    if not np.isfinite(errors).all():
        raise ArithmeticError("nonfinite residuals")
    return dict(metrics=dict(max_error=max(errors),best_floor=max(floors)),rows=rows,checks=len(errors))


if __name__ == "__main__":
    job = json.load(sys.stdin)
    if job["cell"]["id"] != "blocks":
        raise ValueError("unknown cell")
    print(json.dumps(evaluate(job["settings"]),allow_nan=False))
