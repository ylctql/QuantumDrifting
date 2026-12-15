"""NATIVE-054. Full three-qubit information and interval verification."""
from relative_one_bit import (np, SIGMA, I, projector, rho, Z, json, sys, rotation_checks,
                              positivity)
from collision_output import SINGLET
from mpmath import iv
from fractions import Fraction as Q


def information(check):
    group, _ = rotation_checks(check)
    zero = np.array([0., 1., 1., 0.])/np.sqrt(2)
    pair = np.eye(4)
    w0 = (3-np.sqrt(3))/2
    best = np.sqrt(w0)*zero+np.sqrt(1-w0)*SINGLET
    cap = 4-2*np.sqrt(3)
    basis = np.array([I,*SIGMA])
    paulis = np.array([[np.kron(a, b) for b in basis] for a in basis])
    seeds = np.random.default_rng(5401)
    programs = [best, SINGLET, zero, pair[0], pair[3], pair[1],
                *list(seeds.normal(size=(24,4))+1j*seeds.normal(size=(24,4)))]
    values = []
    for prog in programs:
        v = prog/np.linalg.norm(prog)
        w = sum(abs(u@v)**2 for u in (zero, pair[0], pair[3]))
        delta = abs(v[0])**2-abs(v[3])**2
        # Direct Haar average of the state and its derivative about a mixed teacher.
        coeff = np.trace(paulis @ projector(v), axis1=2, axis2=3).real
        state, deriv = 0., 0.
        for r in group:
            t = np.eye(4)
            t[1:,1:] = r
            bc = np.einsum("ij,ijab->ab", t @ coeff @ t.T, paulis)/4
            state += np.kron(I/2, bc)/len(group)
            deriv += np.kron(rho(r@Z)-I/2, bc)/len(group)
        check(np.trace(state), 1.)
        check(np.trace(deriv), 0.)
        eig, vec = np.linalg.eigh(state)
        check(min(0., eig.min()), 0.)
        den = eig[:,None]+eig[None,:]
        d = vec.conj().T @ deriv @ vec
        sld = vec @ np.divide(2*d, den, where=den>1e-12, out=np.zeros_like(d)) @ vec.conj().T
        check((state @ sld+sld @ state)/2, deriv)
        val = np.trace(state @ sld @ sld).real
        predicted = (delta**2/(2*w) if w>1e-12 else 0.)+4*abs(SINGLET@v)**2*abs(zero@v)**2/(3-2*w)
        check(val, predicted)
        check(max(0., val-cap), 0.)
        # A spectral measurement of the SLD attains the directional bound.
        _, p = np.linalg.eigh(sld)
        y = np.diag(p.conj().T @ state @ p).real
        z = np.diag(p.conj().T @ deriv @ p).real
        check(np.sum(np.divide(z**2, y, where=y>1e-12, out=np.zeros_like(y))), val)
        values.append(float(val))
    check(values[0], cap)
    return dict(samples=len(values), max_info=max(values), optimal_triplet=w0,
                parallel=values[3], antiparallel=values[5])


def enclosed(cfg):
    iv.dps = cfg["precision"]
    f = iv.mpf
    beta, step = iv.pi/5, f(cfg["step"])
    sb, cb = iv.sin(beta), iv.cos(beta)
    C, B, D = (iv.sqrt(5)-1)/2, sb/2, cb/2
    A = 1-D
    u = iv.sqrt(A**2+B**2)
    info = 4-2*iv.sqrt(3)
    tau1, tau2 = f(1)/3, f(47)/100
    def evaluate(r, e):
        p = e+(1-2*e)*(1-r*sb)/3
        a0, a1 = step*p, step*(p-1)
        w1 = C*e+(1-2*e)*(C-r*(A*sb+B*cb))/3
        w0 = C-w1
        slope = (1-2*e)*r*(B*sb+D*cb)/3
        gain = r**2/2*(slope*(iv.sin(a0)-iv.sin(a1))
                        -2*w0*iv.sin(a0/2)**2-2*w1*iv.sin(a1/2)**2)
        x = r*u/C
        def upper(tau):
            return r**4*(B**2+D**2)*tau/(4*C*(1-x)*(1+x*tau))
        L = C-r*u
        M = iv.pi*r*B/2
        if not (L > M and x < 1):
            raise ArithmeticError("invalid risk inequality")
        K = (L+iv.sqrt(L*L-M*M))/2
        gamma = r**4*D**2*info/(4*K)
        return dict(gain=gain, gradient=gamma, binary=r**4*D**2/(8*K),
                    sep=upper(tau1), st=upper(tau2), K=K, gradient_gap=gain-gamma,
                    sep_gap=gain-upper(tau1), st_gap=gain-upper(tau2),
                    uniform_error=(gain-gamma)/(r**2*B))

    def lower(x):
        return float(np.nextafter(float(x.a), -np.inf))
    def upper(x):
        return float(np.nextafter(float(x.b), np.inf))
    main = evaluate(f("0.2"), f("0"))
    point = {k: [lower(v), upper(v)] for k,v in main.items()}

    def interval(lo,hi):
        return f([f(lo.numerator)/lo.denominator, f(hi.numerator)/hi.denominator])
    stack = [(0, *map(Q,cfg["radius"]), *map(Q,cfg["flip"]))]
    leaves = []
    targets = ["st_gap","gradient_gap","sep_gap"]
    while stack:
        depth, a,b,c,d = stack.pop()
        values = evaluate(interval(a,b),interval(c,d))
        if all(values[k] > 0 for k in targets):
            leaves.append((depth, [lower(values[k]) for k in targets]))
        elif depth < cfg["depth"]:
            if b-a >= 4*(d-c):
                m = (a+b)/2
                stack.extend([(depth+1,a,m,c,d),(depth+1,m,b,c,d)])
            else:
                m = (c+d)/2
                stack.extend([(depth+1,a,b,c,m),(depth+1,a,b,m,d)])
        else:
            raise ArithmeticError("unresolved interval")
    return point, dict(boxes=len(leaves), max_depth=max(d for d,v in leaves),
                       lower=dict(zip(targets,np.min([v for d,v in leaves], axis=0))))


def evaluate(cfg):
    errors = []
    def check(x,y):
        errors.append(float(np.max(np.abs(np.asarray(x)-y))))

    details = information(check)
    positivity(10)
    point, cover = enclosed(cfg)
    check(point["gain"], .00009019029855167685)
    check(point["st"], .00008797729187982282)
    # Cross-check the analytic remainder and the quadratic majorant.
    t = np.linspace(0, np.pi, 1025)
    check(max(0., np.max(t-np.sin(t)-np.pi*np.sin(t/2)**3)),0.)
    K = point["K"][0]
    L = (np.sqrt(5)-1)/2-.2*np.hypot(1-np.cos(np.pi/5)/2,np.sin(np.pi/5)/2)
    M = .05*np.pi*np.sin(np.pi/5)
    check(L-M*np.sin(t/2)-K*np.cos(t/2)**2,
          K*(np.sin(t/2)-M/(2*K))**2)
    if not np.isfinite(errors).all():
        raise ArithmeticError("nonfinite residuals")
    return dict(metrics=dict(max_error=max(errors), gradient_gap=point["gradient_gap"][0],
                             uniform_error=point["uniform_error"][0], box_margin=min(cover["lower"].values())),
                fisher=details, nominal=point, cover=cover, checks=len(errors))


if __name__ == "__main__":
    job = json.load(sys.stdin)
    if job["cell"]["id"] != "fisher":
        raise ValueError("unknown cell")
    print(json.dumps(evaluate(job["settings"]), allow_nan=False))
