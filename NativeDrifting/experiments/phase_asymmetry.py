"""NATIVE-053: common-frame prior, exact binary risk and mirror controls."""
from relative_one_bit import (np, json, sys, pi, product, I, ID, X, Y, Z, SIGMA, TB, BC, SYM,
                              gate, ANGLE, projector, axis, rho, loss, branches,
                              bit_law, angles, positivity, rotation_checks)
from collision_output import SINGLET


def binary_checks(check):
    # Total spin 1/2 doublets from a BC singlet or triplet, same phase convention.
    k = np.eye(2)
    pair = np.eye(4)
    zero = (pair[1]+pair[2])/np.sqrt(2)
    sing = np.kron(I, SINGLET)
    tri = np.array([np.sqrt(2/3)*np.kron(k[1], pair[0])-np.kron(k[0], zero)/np.sqrt(3),
                    np.kron(k[1], zero)/np.sqrt(3)-np.sqrt(2/3)*np.kron(k[0], pair[3])])
    check(sing.T @ sing+tri.T @ tri, ID-SYM)
    rng = np.random.default_rng(5301)
    largest = 0.
    count = 0
    for s, phase in product([0., .1, .25, .5, .75, .9, 1.], [0., .8, pi/2]):
        v = np.sqrt(s)*sing+np.exp(1j*phase)*np.sqrt(1-s)*tri
        effect = v.T @ v.conj()
        check(effect @ effect, effect)
        for sigma in SIGMA:
            gen = np.kron(sigma, np.eye(4))+np.kron(I, np.kron(sigma, I)+np.kron(I, sigma))
            check(gen @ effect, effect @ gen)
        for program in [pair[0], zero, SINGLET, *list(rng.normal(size=(9,4))+1j*rng.normal(size=(9,4)))]:
            prog = program/np.linalg.norm(program)
            w = 1-abs(SINGLET @ prog)**2
            w = min(1., max(0., w))
            x, y = s*(1-w), (1-s)*w/3
            mat = np.kron(I, prog)
            reduced = mat.conj() @ effect @ mat.T
            p = np.trace(reduced).real/2
            mag = np.linalg.norm(np.trace(SIGMA @ reduced, axis1=1, axis2=2))/2
            check(p, x+y)
            check(max(0., mag-(p if x <= y else 2*np.sqrt(x*y))), 0.)
            check(max(0., 2*mag**2-p*(1-p)), 0.)
            if 1e-12 < p < 1-1e-12:
                largest = max(largest, mag**2/(p*(1-p)))
            count += 1
    check(largest, .5)
    return dict(effects_and_programs=count, max_response=largest)


def evaluate(cfg):
    errors = []

    def check(x, y):
        errors.append(float(np.max(np.abs(np.asarray(x)-y))))

    r, beta, step, t = [cfg[k] for k in ("radius", "beta", "step", "t")]
    h = np.radians(cfg["offsets_deg"])
    prior = np.array([-np.sin(h[1]), np.sin(h[0])])
    prior /= prior.sum()
    ch, sh = np.cos(h), np.sin(h)
    C = prior @ ch
    A, B, D = (prior @ (v*w) for v, w in [(ch, ch), (ch, sh), (sh, sh)])
    check([prior@sh, A+D, C, B, D], np.array([0., 1., (np.sqrt(5)-1)/2,
                                           np.sin(beta)/2, np.cos(beta)/2]))
    check(prior @ np.sin(h+beta), C*np.sin(beta))
    cert = positivity(10)
    binary = binary_checks(check)
    group, _ = rotation_checks(check)
    u = gate(BC, -ANGLE) @ gate(TB, ANGLE)
    event = u.conj().T @ ((ID-TB)/2) @ u
    for q, phase, rot in product([-.8, .2, 2.1], [*h, 0., t, -t, 2*t, -2*t], group):
        b = rot @ axis(q+pi/2-beta)
        p = sum(np.trace(event @ np.kron(rho(rot@v), np.kron(rho(b),rho(b))))
                for v in branches(r, q+phase))/2
        check(p, bit_law(r, phase, beta))
        check(loss(r, q+phase, q), r*r/2*(1-np.cos(phase)))

    def channel(shift, mirror=1, times=None):
        y = bit_law(r, mirror*h, shift)
        if times:
            y = y*(1-4.**(-times))
        return np.column_stack([1-y, y])

    def score(law, act=None):
        check(law.sum(axis=1), 1.)
        a = (prior*ch) @ law
        b = (prior*sh) @ law
        if act is None:
            act = np.arctan2(b, a)
        check(max(0., np.max(abs(act))-pi), 0.)
        risk = 0.
        kernel = 0.
        for i, j in product(range(2), range(len(act))):
            weight = prior[i]*law[i,j]
            risk += weight*loss(r, h[i], act[j])
            val = r*axis(h[i])-r*axis(act[j])
            kernel += weight*(val@val)/2
        check(kernel, 2*risk)
        gain = initial-risk
        check(gain, r*r/2*(a @ (np.cos(act)-1)+b @ np.sin(act)))
        return dict(gain=gain, risk=risk, kernel_risk=kernel, action=act.tolist(),
                    conditional=(law @ act).tolist())

    initial = r*r/2*(1-C)
    act = angles(r, beta, step)
    base = channel(beta)
    actual = score(base, act)
    unrestricted = score(base)
    mirror_fixed = score(np.hstack([base, channel(beta, -1)])/2, np.r_[act, -act])
    straight = score(channel(0.))
    repeated = [dict(tests=j, **score(channel(beta, times=j))) for j in range(1, 10)]
    noisy = [dict(rate=e, gain=score((1-e)*base+e*base[:, ::-1],act)["gain"])
             for e in cfg["bit_errors"]]

    def mirror_policy(shift):
        left, right = channel(shift), channel(shift, -1)
        a = (prior*ch) @ (left+right)
        b = (prior*sh) @ (left-right)
        actions = np.arctan2(b, a)
        full = np.hstack([left,right])/2
        return dict(beta=shift, **score(full, np.r_[actions,-actions]))

    # Development search for an attainable exact-gradient control.
    choices = [mirror_policy(x) for x in np.linspace(-pi/2, pi/2, 129)]
    best = max(choices, key=lambda z:z["gain"])
    for item in (best, dict(beta=beta, **mirror_fixed)):
        shift, ab = item["beta"], item["action"][:2]
        for x in np.linspace(-pi, pi, 31):
            f = lambda sign: np.array([1-bit_law(r,sign*x,shift),bit_law(r,sign*x,shift)]) @ ab
            check((f(1)-f(-1))/2, r*(ab[0]-ab[1])*np.cos(shift)*np.sin(x)/3)
    # Independent replay of the paired, symmetric control of 052.
    r0,d0,b0,e0 = cfg["mirror"]
    a0 = angles(r0,b0,e0)
    y0 = bit_law(r0,np.array([d0,-d0]),b0)
    law0 = np.column_stack([1-y0,y0])
    raw = np.array([[loss(r0,x,y) for y in a0] for x in [d0,-d0]])
    flip = np.array([[loss(r0,x,-y) for y in a0] for x in [d0,-d0]])
    old = loss(r0,d0,0)-np.sum(law0*raw)/2
    mirrored = loss(r0,d0,0)-np.sum(law0*raw+law0[::-1]*flip)/4
    check(old, mirrored)
    check(old, .0005688305339419004)
    check((law0@a0-law0[::-1]@a0)/2, np.sin([d0,-d0])*e0*r0*np.cos(b0)/3)
    # Risk bounds, including binary joint measurements plus public coins.
    a = r*np.hypot(A,B)/C
    assert 0 < a < 1
    def measure_cap(tau):
        # Majorant for x^2/(1-a*x) on [-1,1] touching at -tau and 1.
        z = np.linspace(-1,1,101)
        K = a/((1-a)*(1+a*tau)**2)
        den = 1-a*z
        cap = (z*z+K*(1-z)*(z+tau)**2)/den
        check(np.diff(cap,n=3), 0.)
        check((1/(1+tau))*(tau*tau/(1+a*tau)+tau/(1-a)),
              tau/((1-a)*(1+a*tau)))
        return r**4*(B*B+D*D)*tau/(4*C*(1-a)*(1+a*tau))

    sep, st = measure_cap(1/3), measure_cap(.47)
    Cstar = C-r*np.hypot(A,B)-pi*r*abs(B)/2
    assert Cstar > 0
    gradient = r**4*D*D/(8*Cstar)
    check(max(0., best["gain"]-gradient, repeated[1]["gain"]-st), 0.)
    # Fixed physical bit. Centered steps have this field at every phase.
    def field(x):
        z = bit_law(r,x,beta)
        return (1-z)*act[0]+z*act[1]
    def derivative(x):
        return (field(x+pi/2)-field(x-pi/2))/2
    def ratio(x):
        return derivative(x)/derivative(-x)
    check(actual["conditional"], field(h))
    check(field(0.), 0.)
    check(derivative(t), r*step*np.cos(t+beta)/3)
    interval = np.linspace(h[1],h[0],101)
    contraction = 1-step*r*np.cos((h[0]-h[1])/2)/3
    check(max(0., np.max(abs(interval-field(interval))-contraction*abs(interval))), 0.)
    if not np.isfinite(errors).all():
        raise ArithmeticError("nonfinite residuals")
    return dict(metrics=dict(max_error=max(errors), sep_gap=actual["gain"]-sep,
                             st_gap=actual["gain"]-st, exact_gradient_gap=actual["gain"]-gradient,
                             cycle_gap=abs(ratio(t)**2-ratio(2*t))), checks=len(errors),
                initial=initial, prior=prior.tolist(), moments=[C,A,B,D], a=a, Cstar=Cstar,
                bounds=dict(sep=sep, one=sep, two=st, gradient=gradient), binary=binary,
                actual=actual, posterior=unrestricted, repeated=repeated, noise=noisy,
                mirrored_symmetric=[old,mirrored], mirror_fixed=mirror_fixed, mirror_search=best,
                ratios=[ratio(t),ratio(2*t)], straight_free=straight, contraction=contraction,
                bernstein=cert, kernel_gain=2*unrestricted["gain"])


if __name__ == "__main__":
    job = json.load(sys.stdin)
    if job["cell"]["id"] != "asymmetry":
        raise ValueError("unknown cell")
    print(json.dumps(evaluate(job["settings"]), allow_nan=False))
