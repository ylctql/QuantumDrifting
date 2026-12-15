"""NATIVE-058: endpoint mean fields vs whole-circle and support-only tests."""
from fixed_frame_history import (np, json, sys, pi, H, R, SCALE, PRIOR, step_law, follow,
                                 bayes, channel)
from pooled_angular_momentum import diagonal, kernel


def harmonics(k, h):
    x = np.cos(h)
    p, q = np.ones_like(x), x
    for n in range(2,k+1):
        p, q = q, ((2*n-1)*x*q-(n-1)*p)/n
    return k*(p-x*q)/np.sin(h)


def update(law, hit):
    out = np.zeros((len(law),law.shape[1]+1))
    out[:,1:] += law*hit
    out[:,:-1] += law*(1-hit)
    return out


def evaluate(cfg):
    err = []
    def check(a,b):
        err.append(float(np.max(np.abs(np.asarray(a)-b))))
    beta, step, t = cfg["beta"],cfg["step"],cfg["probe"]
    p0 = step_law(0.,beta)
    phase = np.r_[H,0.,pi,t,-t,pi-2*beta,-pi+2*beta]
    nmax = max(cfg["budgets"])
    mat = np.column_stack([harmonics(i,H) for i in [4,9]])
    # Direct Legendre series derivative independent of the recurrence.
    for j, k in enumerate([4,9]):
        check(mat[:,j],np.sin(H)*np.polynomial.Legendre.basis(k).deriv()(np.cos(H)))
    rows = {name:[] for name in ("original","fixed","pooled")}
    def record(arm, n, law, expected, actions=None):
        check(law.sum(axis=1),1.)
        check(min(0.,law.min()),0.)
        weights = law[:2]*PRIOR[:,None]
        if actions is None:
            actions = np.angle(np.exp(1j*H) @ weights)
        check(max(0.,abs(actions).max()-pi),0.)
        risk = float((weights*SCALE*(1-np.cos(H[:,None]-actions))).sum())
        check(risk,expected)
        mean = law @ actions
        if arm != "original":
            check(mean[6],mean[2])
        coefs = np.linalg.solve(mat,mean[:2])
        rec = dict(n=n,mean=mean.tolist(),risk=risk,coeff=coefs.tolist(),
                   fit_error=float(np.max(abs(mat@coefs-mean[:2]))),
                   witness=float(max(abs(mean[2]),abs(mean[3]))),
                   centered=float(max(abs(mean[3]-mean[2]),abs((mean[4]+mean[5])/2-mean[2]))))
        rows[arm].append(rec)
    original, _ = follow(nmax,beta,step,check)
    p = step_law(phase,beta)
    fixed = channel(nmax,p[:2])
    live = bank = np.ones((len(phase),1))
    z = R*np.sin(phase+beta)
    for n in range(1,nmax+1):
        prev = step*((n-1)*p0-np.arange(n))
        h = phase[:,None]-prev
        hit = step_law(h,beta)
        check(step*(p0-hit),step*R/3*(np.sin(h+beta)-np.sin(beta)))
        live = update(live,hit)
        terminal = step*(n*p0-np.arange(n+1))
        principal = np.arctan2(np.sin(terminal),np.cos(terminal))
        record("original",n,live,original[n],principal)
        bank = update(bank,p[:,None])
        record("fixed",n,bank,fixed[n])
        if n in cfg["budgets"]:
            full = np.hstack([diagonal(n,k,z) @ kernel(n,k).T for k in range(n%2,n+1,2)])
            record("pooled",n,full,bayes(full[:2]))
    check(rows["pooled"][0]["mean"],rows["fixed"][0]["mean"])
    checks = {}
    for name, items in rows.items():
        first, last = (np.array(row["mean"][:2]) for row in [items[8],items[-1]])
        checks[name] = dict(det_9_to_end=np.linalg.det(np.array([first,last])),
                            min_coefficient=min(min(x["coeff"]) for x in items),
                            negative=[x["n"] for x in items if min(x["coeff"])<0],
                            min_witness=min(x["witness"] for x in items),
                            min_centered=min(x["centered"] for x in items))
    all_rows = sum(rows.values(),[])
    if not np.isfinite(err).all():
        raise ArithmeticError("nonfinite residuals")
    return dict(metrics=dict(max_error=max(err),fit_error=max(x["fit_error"] for x in all_rows),
                             min_witness=min(x["witness"] for x in all_rows),
                             min_centered=min(x["centered"] for x in all_rows)),
                summary=checks,checks=len(err),phases=phase.tolist(),basis=mat.tolist(),rows=rows)


if __name__ == "__main__":
    job = json.load(sys.stdin)
    if job["cell"]["id"] != "fields":
        raise ValueError("unknown cell")
    print(json.dumps(evaluate(job["settings"]),allow_nan=False))
