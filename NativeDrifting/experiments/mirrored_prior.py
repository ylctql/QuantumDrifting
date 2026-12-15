"""NATIVE-061. Actual mirrored tasks, hidden constant frames and finite readout budgets."""
from fixed_frame_history import (np, pi, R, H, SCALE, PRIOR, step_law, binomials, sys, json)
from history_kernel_test import update
from pooled_angular_momentum import diagonal, kernel
from collective_calibration import gauss, integrate


def group_count(n, axis, extra=0):
    # One latent polar angle and azimuth for the entire count.
    z,w = gauss(n+n//2+1+extra)
    weights = (2*n+1)*w/2*((1+z)/2)**(2*n)
    m = n//2+1+extra
    u = np.cos(pi*(np.arange(m)+.5)/m)
    p = (1+axis*z[:,None]+np.sqrt((R**2-axis**2)*(1-z*z))[:,None]*u)/2
    return weights @ binomials(n,p).reshape(len(z),m,n+1).mean(axis=1)


def evaluate(cfg):
    errors = []
    def check(x,y):
        errors.append(float(np.max(np.abs(np.asarray(x)-y))))
    delta = np.deg2rad(cfg["delta_deg"])
    h = np.r_[H,0.,delta,-delta]
    mass = cfg["mass"]
    prior = np.r_[(1-mass)*PRIOR, [mass/3]*3]
    check(prior.sum(),1.)
    check(prior @ np.sin(h),0.)
    beta,step = cfg["beta"],cfg["step"]
    directions = np.exp(1j*h)
    z = R*np.sin(h+beta)
    if min(np.diff(np.sort(z))) <= 0 or prior @ np.cos(h) <= 0:
        raise ValueError("repeated projection or bad prior")
    rows = {name:[] for name in ("original","fixed","pooled","group")}
    def record(arm,n,law,bits,actions=None):
        check(law.sum(axis=1),1.)
        check(min(0.,law.min()),0.)
        check(max(0,bits-n),0.)
        w = prior[:,None]*law
        v = directions @ w
        if actions is None:
            actions = np.angle(v)
            check(max(0.,actions.max()-h.max(),h.min()-actions.min()),0.)
        risk = float(SCALE*np.sum(w*(1-np.cos(h[:,None]-actions))))
        check(risk,SCALE*(1-np.real(v @ np.exp(-1j*actions))))
        if arm != "original":
            check(risk,SCALE*(1-np.abs(v).sum()))
        mean = law @ actions
        row = dict(n=n,reads=bits,risk=risk,mean=mean.tolist(),
                   centered=float(abs((mean[3]+mean[4])/2-mean[2])))
        if arm=="pooled":
            # Last n+1 columns have maximal teacher spin.
            row.update(extreme=float(abs(actions[-1]-actions[-n-1])),
                       adjacent=float(abs(actions[-1]-actions[-2])))
        rows[arm].append(row)
        return risk
    p = step_law(h,beta)
    p0 = step_law(0.,beta)
    live = bank = np.ones((len(h),1))
    gains = []
    for n in range(1,max(cfg["budgets"])+1):
        prev = step*((n-1)*p0-np.arange(n))
        live = update(live,step_law(h[:,None]-prev,beta))
        action = np.angle(np.exp(1j*step*(n*p0-np.arange(n+1))))
        record("original",n,live,n,action)
        bank = update(bank,p[:,None])
        check(bank,binomials(n,p))
        record("fixed",n,bank,n)
        if n not in cfg["budgets"]:
            continue
        full = np.hstack([diagonal(n,k,z) @ kernel(n,k).T for k in range(n%2,n+1,2)])
        risk = record("pooled",n,full,(full.shape[1]-1).bit_length())
        bits = ((n+1)*(2*n+1)-1).bit_length()+n.bit_length()
        if bits<=n:
            law = np.array([group_count(n,x) for x in z])
            check(law[0],integrate(n,n,check))
            check(law[1],law[0,::-1])
            check(law[3],group_count(n,z[3],extra=3))
            gains.append(record("group",n,law,bits)-risk)
    check(rows["pooled"][0]["mean"],rows["fixed"][0]["mean"])
    check(rows["original"][0]["mean"],step*(p0-p))
    stats = {name:min(entries,key=lambda r:r["centered"]) for name,entries in rows.items()}
    if not np.isfinite(errors).all():
        raise ArithmeticError("nonfinite residuals")
    return dict(checks=len(errors),phase=h.tolist(),prior=prior.tolist(),axis=z.tolist(),
                blind=float(SCALE*(1-prior @ np.cos(h))),rows=rows,minima=stats,
                metrics=dict(max_error=max(errors),min_group_gain=min(gains),
                             min_centered=min(stats[key]["centered"] for key in ("fixed","original","pooled")),
                             min_label_gap=min(min(row["extreme"],row["adjacent"]) for row in rows["pooled"])))


if __name__ == "__main__":
    job = json.load(sys.stdin)
    if job["cell"]["id"] != "five":
        raise ValueError("unknown cell")
    print(json.dumps(evaluate(job["settings"]),allow_nan=False))
