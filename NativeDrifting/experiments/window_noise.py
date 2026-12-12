"""Finite-shot measurements of replayable, continuously detuned Rz events."""
import time

import numpy as np
from scipy.optimize import linear_sum_assignment


class BudgetEnd(Exception):
    pass


class Windows:
    """Private simulated phases. Learners receive only handles and paid binomial counts."""
    def __init__(self, draw, rng, replay, cap):
        self._draw, self._rng = draw, rng
        self.replay, self.cap = replay, cap
        self.calls = self.opened = self.peak = self.touched = 0
        self.assignment_ns = 0

    def open(self, count):
        self.opened += count
        return EventBatch(self, self._draw(count))


class EventBatch:
    def __init__(self, device, angles):
        self._device, self._angles = device, angles
        self._used = np.zeros(len(angles),dtype=np.int64)

    def read(self, ids, readers, shots):
        ids, readers, shots = np.broadcast_arrays(ids,readers,shots)
        flat = ids.ravel()
        counts = shots.ravel()
        charge = int(counts.sum())
        d = self._device
        remaining = d.cap-d.calls
        partial = charge > remaining
        if partial:
            counts = np.minimum(counts,np.maximum(0,remaining-(np.cumsum(counts)-counts)))
        used = np.bincount(flat,weights=counts,minlength=len(self._used)).astype(np.int64)
        if np.any(self._used+used > d.replay):
            raise ValueError("Event replay limit exceeded")
        d.touched += int(np.count_nonzero((self._used==0)&(used>0)))
        self._used += used
        d.peak = max(d.peak,int(self._used.max(initial=0)))
        d.calls += int(counts.sum())
        if partial:
            raise BudgetEnd
        prob = np.cos((self._angles[ids]-readers)/2)**2
        return d._rng.binomial(shots,np.clip(prob,0,1))


def templates(k,width):
    return width*((2*np.arange(k)+1)/k-1)


def panel_statistics(angles,centres):
    # All allowed phases lie in one convex-cost arc; sorted matching is optimal.
    sorted_angles = np.sort(angles)
    bins = sorted_angles.reshape(len(centres),-1)
    return (np.exp(1j*(bins-centres[:,None])).mean(),
            np.exp(1j*sorted_angles).mean(), np.exp(2j*sorted_angles).mean())


def score(offset, panels, centre_moments):
    phase = np.exp(1j*offset)
    return {"error":[float(max(0,(1-(p[0]*phase.conjugate()).real)/2)) for p in panels],
            "ramsey_1_2":[float(abs(centre_moments[j]*phase**(j+1)-panels[1][j+1])) for j in range(2)]}


def tilt(device, readers, g, rng, replay):
    # Each slot needs one accepted event at the frozen reader. Oversize proposals
    # are dropped before opening a teacher window; both sides use the same kernel.
    active = np.repeat(readers,g)
    shifted_sum = 0
    while len(active):
        counts = rng.poisson(2,len(active))
        legal = counts<=replay-2
        xs = active[legal]
        if not len(xs):
            continue
        batch = device.open(len(xs))
        ids = np.arange(len(xs))
        accepted = batch.read(ids,xs,counts[legal])==counts[legal]
        good = ids[accepted]
        if len(good):
            plus = batch.read(good,xs[accepted]+np.pi/2,1)
            minus = batch.read(good,xs[accepted]-np.pi/2,1)
            shifted_sum += int((plus-minus).sum())
        retry = np.ones(len(active),bool)
        retry[np.flatnonzero(legal)[accepted]] = False
        active = active[retry]
    # lambda=2 cancels the parameter-shift factor 1/2.
    return shifted_sum/(g*len(readers))


def ot_design(method,k,replay,c):
    b = k if method=="dense-ot" else min(k,c["b"],replay-2)
    if b+2>replay:
        return None
    g = min(c["g"], max(1,(replay-b)//2))
    s = min(c["s"],(replay-2*g)//b)
    return b,g,s


def ot_step(device,x,g,s):
    b = len(x)
    batch = device.open(b)
    ids = np.arange(b)
    cost = -batch.read(ids[:,None],x[None,:],s)
    tick = time.perf_counter_ns()
    event,reader = linear_sum_assignment(cost)
    device.assignment_ns += time.perf_counter_ns()-tick
    hi = batch.read(event,x[reader]+np.pi/2,g)
    lo = batch.read(event,x[reader]-np.pi/2,g)
    return (hi-lo).mean()/(2*g)


def checkpoints(cap):
    return sorted({cap}|{q for i in range(5,cap.bit_length()+1) for q in (2**i,3*2**(i-1)) if q<=cap})


def trial(method,c,k,replay,seed,truth,spec):
    cap = spec["teacher_cap"]
    width = spec["half_width"]
    centres = templates(k,width)
    design = ot_design(method,k,replay,c) if method.endswith("-ot") else None
    if method.endswith("-ot") and design is None:
        return dict(status="infeasible",minimum_replay=k+2,teacher_calls=0)
    sr = np.random.SeedSequence(seed).spawn(9)
    source_rng,reader_rng,proposal_rng,student_rng,student_bits,order_rng = [
        np.random.default_rng(st) for st in sr[:6]]
    device = Windows(lambda count:truth+source_rng.uniform(-width,width,count),reader_rng,replay,cap)
    panels = [panel_statistics(truth+np.random.default_rng(st).uniform(-width,width,spec["panel_size"]),
                               centres) for st in sr[6:8]]
    moments = [np.exp(1j*l*centres).mean() for l in (1,2)]
    u = 0.
    model = Windows(lambda count:u+student_rng.choice(centres,count),student_bits,replay,2**60)
    limits = checkpoints(cap)
    curve = []
    updates = hits = fit_shots = last_paid = 0
    first = confirmed = None
    last_ok = False

    def record(limit,offset,paid):
        nonlocal first, confirmed, last_ok
        point = score(offset,panels,moments)
        ok = max(point["error"])<=spec["threshold"]
        if ok and first is None:
            first = limit
        if ok and last_ok:
            confirmed = limit
        curve.append(dict(budget=limit,model_paid=paid,u=float(offset),**point))
        last_ok = ok

    while len(curve)<len(limits) and confirmed is None:
        before,old = last_paid,u
        # If the current deployed model passes, monitoring can stop inside
        # an unfinished update. A fully paid update exactly at a checkpoint
        # is applied before scoring. Neither panel is used to set a gradient.
        phase = np.exp(-1j*u)
        same_model_ok = all((1-(p[0]*phase).real)/2<=spec["threshold"] for p in panels)
        possible_stop = len(curve)+(0 if last_ok else 1)
        device.cap = limits[possible_stop] if same_model_ok and possible_stop<len(limits) else cap
        completed = True
        try:
            if method=="physics":
                # Likelihood maximizer for the independent, one-read-per-event arm;
                # repeated-read candidates use the same marginal moment estimator.
                next_limit = limits[len(curve)]
                amount = next_limit-device.calls
                copies = min(c["reads_per_event"],replay)
                shots = np.minimum(copies,amount-np.arange(0,amount,copies))
                batch = device.open(len(shots))
                hits += int(batch.read(np.arange(len(shots)),np.pi/2,shots).sum())
                fit_shots += amount
                u = np.arcsin(np.clip((2*hits/fit_shots-1)/np.sinc(width/np.pi),-1,1))
            else:
                if method=="qdm":
                    rows = min(k,c["rows"] or k)
                    x = u+centres[order_rng.choice(k,rows,replace=False)]
                    gradient = tilt(device,x,c["g"],proposal_rng,replay)-tilt(model,x,c["g"],proposal_rng,replay)
                else:
                    b,g,s = design
                    x = u+centres[order_rng.choice(k,b,replace=False)]
                    gradient = ot_step(device,x,g,s)
                u += c["eta"]*gradient/(1+updates/8)
            u = float(np.clip(u,-spec["offset_bound"],spec["offset_bound"]))
            updates += 1
            last_paid = device.calls
        except BudgetEnd:
            completed = False
        while len(curve)<len(limits) and limits[len(curve)]<=device.calls and confirmed is None:
            limit = limits[len(curve)]
            use_new = completed and limit==device.calls
            record(limit,u if use_new else old,last_paid if use_new else before)
        if not completed:
            break
    independent = panel_statistics(truth+np.random.default_rng(sr[8]).uniform(-width,width,spec["panel_size"]),centres)
    final_u = curve[-1]["u"]
    audit_error = float(max(0,(1-(independent[0]*np.exp(-1j*final_u)).real)/2))
    return dict(status="hit" if confirmed is not None else "censored",first_grid=first,
                confirmed_grid=confirmed,teacher_calls=device.calls,new_events=device.opened,
                measured_events=device.touched,peak_replays=device.peak,model_calls=model.calls,
                updates=updates,ot_design=list(design) if design else None,
                assignment_ns=int(device.assignment_ns),audit_error=audit_error,curve=curve)
