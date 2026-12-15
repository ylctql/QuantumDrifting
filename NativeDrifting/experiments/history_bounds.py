"""NATIVE-056. Concave Bayesian recursion and information-rate inequalities."""
from fixed_frame_history import A, B, SCALE, PRIOR, np, json, sys, risk, local, envelope


def chord(n, grid, segments, check):
    domain = np.arange(grid+1)/grid
    value = risk(domain, 1-domain)
    curves = [np.interp(PRIOR[0], domain, value)]
    endpoints = np.linspace(-A/2, A, segments+1)
    operators = []
    for left, right in zip(endpoints, endpoints[1:]):
        # Maximum hit score occurs at +A; maximum miss magnitude at -A/2.
        x = B*np.sqrt(1-right**2)/(1-A*right)
        y = B*np.sqrt(1-left**2)/(2+A*left)
        d = y/(x+y)
        p = d*(1+x)
        q = d*(1-x)
        mass = domain*p+(1-domain)*q
        a = np.clip(domain*p/mass,0.,1.)
        b = np.clip(domain*(1-p)/(1-mass),0.,1.)
        check(mass*a+(1-mass)*b,domain)
        operators.append((mass,a,b))
    for _ in range(n):
        new = np.full_like(value,np.inf)
        for w,a,b in operators:
            v = w*np.interp(a,domain,value)+(1-w)*np.interp(b,domain,value)
            new = np.minimum(new,np.minimum(v,v[::-1]))
        check(max(0., np.max(np.diff(new,n=2))),0.)
        check(max(0.,np.max(new-value)),0.)
        value = new
        curves.append(np.interp(PRIOR[0],domain,value))
    return np.array(curves)


def rates(check):
    frac = 1/5
    axis = np.array([-A,B])
    form = np.diag([frac/6,0.])+(1-frac)*np.outer(axis,axis)/2
    rate = np.linalg.eigvalsh(form)[0]
    check(rate,(np.trace(form)-np.sqrt(np.trace(form)**2-4*np.linalg.det(form)))/2)
    theta = np.linspace(0,np.pi,20001)
    cost = frac/6*np.where(theta<np.pi/2,np.sin(theta)**2,1.)
    cost += (1-frac)/2*np.maximum(B*np.cos(theta)-A*np.sin(theta),0.)**2
    check(max(0.,rate-cost.min()),0.)
    check(max(0.,rate-frac/6*B*B/(A*A+B*B)),0.)
    # Uniform bound on each conditional D(midpoint || +/-).
    f = 4-2*np.sqrt(3)
    c = B/np.sqrt(1-A*A)
    k = (-np.log1p(-c)-c)/(c*c)
    max_second = B*B*f/(1-A+A*f/2)
    upper = k*max_second
    x = np.linspace(-1,1,20001)
    z2 = 1-x*x
    check(max(0.,np.max(z2/(1+A*x)-z2/(1-A+A*z2/2))),0.)
    t = np.linspace(-c,c,20001)
    check(max(0., np.max(-np.log1p(t)+t-k*t*t)),0.)
    return dict(separable_lower=rate, invariant_upper=upper, fisher=f,
                second_moment=max_second, log_factor=k, max_abs_score=c,
                parallel_axis_exponent_bound=k*B**2*.5/(1-A+A*.5/2))


def evaluate(cfg):
    errors = []
    def check(a,b):
        errors.append(float(np.max(np.abs(np.asarray(a)-b))))
    n = cfg["n"]
    prev = envelope(n,3,True)
    hi = envelope(n,3,False)
    curve = chord(n,cfg["grid"],cfg["segments"],check)
    coarse = chord(n,cfg["grid"],1,check)
    check(max(0.,np.max(coarse-prev),np.max(curve-hi),np.max(coarse-curve)),0.)
    check(max(0.,np.max(prev-coarse)-1e-6),0.)
    sep = local(n,cfg["k"],check,dense=4)
    check(sep[n], .0035994793569952103)
    earlier = []
    for k in range(1,10):
        y = local(n,k,check)
        earlier.append(min(y[3*k:n]-hi[3*k:n]))
    check(max(0., -min(earlier)), 0.)
    rate = rates(check)
    if not np.isfinite(errors).all():
        raise ValueError("nonfinite")
    return dict(metrics=dict(at62=curve[-1]-sep[-1],max_error=max(errors),
                             exponent_gap=rate["separable_lower"]-rate["invariant_upper"]),
                rates=rate,checks=len(errors),coarse_difference=max(prev-coarse),
                earlier_margin=min(earlier), lower=curve[-1], local=sep[-1], upper=hi[-1],
                curve=curve.tolist())


if __name__ == "__main__":
    job = json.load(sys.stdin)
    if job["cell"]["id"] != "rates":
        raise ValueError("unknown cell")
    print(json.dumps(evaluate(job["settings"]),allow_nan=False))
