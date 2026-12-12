"""Finite-copy neural, transport, likelihood and direct prediction arms."""
import numpy as np
import time
from scipy.optimize import linear_sum_assignment, minimize
from functools import lru_cache
from disorder_source import moments, public_library


class Limit(Exception):
    pass


class Bill:
    def __init__(self, cap, replay):
        self.cap, self.replay = cap, replay
        self.p = self.q = self.events = self.peak = self.inverse = 0

    def charge(self, teacher, total, peak, new=0):
        if teacher:
            if self.replay and peak>self.replay:
                raise ValueError("Teacher event exceeded its replay limit")
            self.events += new
            if self.p + total > self.cap:
                raise Limit()
            self.p += total
            self.peak = max(self.peak,peak)
        else:
            self.q += total
        self.inverse += total

    def record(self):
        return [self.p,self.q,self.events,self.peak,self.inverse]


def fidelity(x,y):
    return np.clip(abs(np.sum(x.conj()*y,axis=-1))**2,0,1)


def drift_side(chain, draw, query, shifts, teacher, cfg, method, bill, rng):
    rows,g = len(query),cfg["shots"]
    pending = np.repeat(np.arange(rows),g)
    values = np.zeros(rows)
    bound = bill.replay-2 if bill.replay else None
    while len(pending):
        tests = rng.poisson(2,len(pending))
        if bound is not None:
            bad = tests>bound
            while np.any(bad):
                tests[bad] = rng.poisson(2,int(bad.sum()))
                bad = tests>bound
        bill.charge(teacher,int(tests.sum()),int(tests.max()),len(tests))
        events = draw(len(tests))
        yes = rng.binomial(tests,fidelity(query[pending],events)) == tests
        if method=="mmd" and bound is not None:
            # Derivative of the truncated exponential kernel drops its highest term.
            yes &= tests<bound
        idx, chosen = pending[yes], events[yes]
        if len(idx):
            bill.charge(teacher,2*len(idx),int(tests[yes].max())+2)
            plus,minus = [rng.binomial(1,fidelity(v[idx],chosen)) for v in shifts]
            np.add.at(values,idx,(plus-minus)/g)
        if method=="mmd":
            break
        pending = pending[~yes]
    return values


def matched_side(draw, query, shifts, teacher, cfg, bill, rng):
    b = len(query)
    s = g = cfg["shots"]
    if bill.replay:
        s = min(s,(bill.replay-2)//b)
        g = min(g,(bill.replay-b*s)//2)
    if min(s,g)<1:
        raise ValueError("Infeasible matching configuration")
    bill.charge(teacher,b*b*s,b*s,b)
    events = draw(b)
    cost = rng.binomial(s,np.clip(abs(query.conj() @ events.T)**2,0,1))
    _,cols = linear_sum_assignment(-cost)
    bill.charge(teacher,2*b*g,b*s+2*g)
    plus,minus = [rng.binomial(g,fidelity(v,events[cols])) for v in shifts]
    return (plus-minus)/(2*g)


def neural(method,cfg,chain,draw_teacher,k,replay,initial,rng,score,budgets):
    angles = initial.copy()
    m, v, visits = np.zeros_like(angles),np.zeros_like(angles),np.zeros_like(angles,int)
    bill = Bill(budgets[-1],replay)
    curve = []
    step = 0
    def snapshot(paid):
        err = score.errors(*moments(chain.bloch(chain.states(angles))))
        curve.append(dict(budget=budgets[len(curve)],error=err,bill=paid,updates=step))
    while len(curve)<len(budgets):
        if step%angles.shape[1]==0:
            order = rng.permutation(angles.shape[1])
        coord = order[step%len(order)]
        count = cfg.get("batch",k)
        rows = rng.choice(k,min(k,count),replace=False)
        model = chain.states(angles)
        query = model[rows]
        phase = np.exp(-.25j*np.pi*chain.signs[coord])
        shifts = (query*phase,query*phase.conj())
        def draw_model(size):
            return model[rng.integers(k,size=size)]
        before = bill.record()
        try:
            if method in ("qdm","mmd"):
                gradient = drift_side(chain,draw_teacher,query,shifts,True,cfg,method,bill,rng)
                gradient -= drift_side(chain,draw_model,query,shifts,False,cfg,method,bill,rng)
            else:
                gradient = matched_side(draw_teacher,query,shifts,True,cfg,bill,rng)
                if method=="debiased-ot":
                    def self_batch(size):
                        return model[rng.choice(k,size,replace=False)]
                    gradient -= matched_side(self_batch,query,shifts,False,cfg,bill,rng)
        except Limit:
            while len(curve)<len(budgets):
                snapshot(before)
            break
        while len(curve)<len(budgets) and bill.p>budgets[len(curve)]:
            snapshot(before)
        key = (rows,coord)
        visits[key] += 1
        t = visits[key]
        m[key] = .9*m[key] + .1*gradient
        v[key] = .99*v[key] + .01*gradient**2
        rate = cfg["rate"]/np.sqrt(1+(t-1)/12)
        angles[key] += rate*(m[key]/(1-.9**t))/(np.sqrt(v[key]/(1-.99**t))+1e-8)
        step += 1
        if len(curve)<len(budgets) and bill.p==budgets[len(curve)]:
            snapshot(bill.record())
    return dict(curve=curve,executed=bill.record())


@lru_cache(maxsize=4)
def observed_pairs(n,family):
    chain,mass,likelihood,means,second = public_library(n,family)
    obs = likelihood.reshape(len(means),len(mass),-1)/3
    pair = obs.transpose(0,2,1) @ (obs*mass[None,:,None])
    pair = np.ascontiguousarray(pair.reshape(len(means),-1))
    # Classical-shadow estimator of each site's Pauli expectation.
    feat = np.zeros((3,chain.dim,n,3))
    for a in range(3):
        feat[a,:,:,a] = 3*chain.z
    return pair,feat.reshape(3*chain.dim,3*n),means,second


def draw_histograms(chain,family,truth,rng,budgets):
    # Simulator-only joint outcome distribution, integrated over the SAME event.
    # Independent continuous jitter, two independent random bases and Born outcomes.
    states,mass = chain.quadrature(12)
    obs = np.concatenate([abs(states@u.T)**2 for u in chain.transforms],axis=1)/3
    joint = (obs.T*np.outer(truth,mass).ravel()) @ obs
    probs = joint.ravel()/joint.sum()
    counts = np.zeros(len(probs),int)
    last = 0
    for budget in budgets:
        counts += rng.multinomial((budget-last)//2,probs)
        last = budget
        yield counts.copy()


def fit_weights(kind,grid,lib,counts,previous):
    used = counts>0
    obs = lib[:,used]
    freq = counts[used]/counts.sum()
    if kind=="point":
        return np.eye(len(grid))[np.argmax(np.log(np.maximum(obs,1e-300)) @ freq)]
    if kind=="smooth":
        sq = ((grid[:,None,:]-grid[None,:,:])**2).sum(axis=2)
        components = np.concatenate([np.exp(-sq/(2*s*s)) for s in (.30,.55,.80)])
        components /= components.sum(axis=1,keepdims=True)
        return components[np.argmax(np.log(np.maximum(components@obs,1e-300)) @ freq)]
    def loss(w):
        p = np.maximum(w@obs,1e-100)
        return -float(freq@np.log(p)), -(obs@(freq/p))
    result = minimize(loss,previous,jac=True,method="SLSQP",bounds=[(0,1)]*len(grid),
                      constraints=[dict(type="eq",fun=lambda w:w.sum()-1,jac=lambda w:np.ones_like(w))],
                      options=dict(ftol=1e-9,maxiter=200))
    if not result.success:
        raise ValueError("Mixture likelihood fit failed: "+result.message)
    w = np.maximum(result.x,0)
    return w/w.sum()


def measurement_arms(chain,family,histograms,score,budgets,configs,seconds_by_arm):
    lib,features,means,seconds = observed_pairs(chain.n,family)
    fits = {}
    for method,index,cfg in configs:
        tick = time.perf_counter()
        curve = []
        w = np.full(len(chain.grid),1/len(chain.grid))
        for budget,counts in zip(budgets,histograms):
            if method=="physics":
                w = fit_weights(cfg["model"],chain.grid,lib,counts,w)
                mean,second = w@means,np.tensordot(w,seconds,axes=1)
            else:
                freq = counts.reshape(len(features),len(features))/(budget/2)
                mean = ((freq.sum(axis=0)+freq.sum(axis=1))/2)@features
                raw = features.T@freq@features
                second = (raw+raw.T)/2
            bill = [budget,0,budget//2,2,0]
            curve.append(dict(budget=budget,error=score.errors(mean,second),bill=bill,
                              updates=len(curve)+1))
        fits[(method,index)] = dict(curve=curve,executed=bill)
        seconds_by_arm[f"{method}/{index}"] = time.perf_counter()-tick
    return fits


def signal_check(chain,family,counts,score):
    """Unbiased same-event minus shuffled-event covariance from paid random-basis shots."""
    _,features,_,_ = observed_pairs(chain.n,family)
    pairs = counts.reshape(len(features),len(features))
    total = counts.sum()
    first = pairs.sum(axis=1)@features
    last = pairs.sum(axis=0)@features
    within = features.T@pairs@features
    between = (np.outer(first,last)-within)/(total*(total-1))
    cov = within/total-between
    a,b = score.panels[0]
    return ((a @ ((cov+cov.T)/2))*b).sum(axis=1)/4
