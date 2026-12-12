"""One independent benchmark instance with paired shifts, starts and three estimators."""
import numpy as np
from scipy.optimize import linear_sum_assignment

from benchmark_collisions import inner, rotate
from branch_mass import ARMS, ScreenBill, read_bill, update_mass
from external_ensembles import STARTS, TASKS, VARIANTS, initial, score, source


def observe(arm, bases, q, pool, axes, repeats, bandwidth, rng, bills):
    k, n_axes = axes.shape
    rows, j, imag, _ = np.indices((k,n_axes,2,repeats)).reshape(4,-1)
    states = bases[:,:,0]
    chosen = axes[rows,j]
    x = states[rows]
    v = bases[rows,:,chosen] * (1j**imag)[:,None]
    signal = np.zeros((k,n_axes,2))
    witness = np.zeros(k)
    for candidates, probs, sign, bill in zip((pool,states),(None,q),(1,-1),bills):
        overlap = np.clip(abs(states.conj() @ candidates.T)**2,0,1)
        pending = np.arange(len(rows))
        anchor_ids = np.empty(len(rows),dtype=int)
        first = True
        while len(pending):
            ids = (rng.integers(len(candidates),size=len(pending)) if probs is None else
                   rng.choice(len(candidates),len(pending),p=probs))
            tests = rng.poisson(bandwidth,len(pending))
            passed = rng.binomial(tests,overlap[rows[pending],ids]) == tests
            successes = int(passed.sum())
            bill.candidates += len(pending)
            bill.tests += int(tests.sum())
            bill.passes += successes
            if first:
                witness += sign*passed.reshape(k,-1).mean(1)
                bill.first_trials += len(pending)
                bill.first_passes += successes
                first = False
            if arm == "mass":
                break
            bill.anchors += successes
            anchor_ids[pending[passed]] = ids[passed]
            pending = pending[~passed]
        if arm != "mass":
            # Probabilities of the same +/-/0 tangent measurement as NATIVE-006.
            anchor = candidates[anchor_ids]
            a,b = inner(x,anchor), inner(v,anchor)
            plus = abs(a+b)**2/2
            total = abs(a)**2 + abs(b)**2
            u = rng.random(len(a))
            bits = (u<plus).astype(int) - ((u>=plus)&(u<total)).astype(int)
            signal += sign*bits.reshape(k,n_axes,2,repeats).mean(3)/2
    tangent = np.zeros((k,bases.shape[1]-1),complex)
    tangent[np.arange(k)[:,None], axes-1] = signal[:,:,0]+1j*signal[:,:,1]
    return witness,tangent


def train(arm, start, pool, task, ref, aux, seed, s, cfg):
    measure, schedule = (np.random.default_rng(x) for x in seed)
    bases = start.copy()
    k,d,_ = start.shape
    q = np.full(k,1/k)
    bills = [ScreenBill(),ScreenBill()]
    points = []
    matched = None
    budgets = cfg["budgets"]
    step = 0
    while len(points)<len(budgets):
        before = read_bill(bills)
        def snapshot():
            return {"step":step, "bill":before, "scores":score(task,bases[:,:,0],q,ref,aux)}
        if step == s["matched_steps"]:
            matched = snapshot()
        # A random subset of local directions keeps six-qubit shots affordable.
        axes = np.argsort(schedule.random((k,d-1)),axis=1)[:,:cfg["axes"]]+1
        w,tangent = observe(arm,bases,q,pool,axes,s["repeats_per_side"],
                            s["bandwidth"],measure,bills)
        spent = sum(b.tests+b.anchors for b in bills)
        while len(points)<len(budgets) and spent>budgets[len(points)]:
            points.append(dict(snapshot(),budget=budgets[len(points)]))
        if len(points)==len(budgets):
            break
        if arm != "mass":
            bases = rotate(bases, tangent*s["move_rate"]/(1+before["copies"]/budgets[-1]))
        if arm != "move":
            q = update_mass(q,w,s["mass_rate"]/(1+step/12)**.65)
        step += 1
    if (matched is None or min(q)<=0 or abs(q.sum()-1)>1e-9 or
            np.max(abs(bases.conj().swapaxes(1,2)@bases-np.eye(d)))>1e-8):
        raise ValueError("Invalid state, mass, or equal-step checkpoint")
    return {"curve":points,"matched":matched,"executed":read_bill(bills)}


def evaluate(s, stage, task, index):
    cfg = s["tasks"][task]
    seeds = np.random.SeedSequence([7102026,{"pilot":0,"confirm":1,"smoke":2}[stage],
                                    TASKS.index(task),index])
    cases = {}
    for variant,child in zip(VARIANTS,seeds.spawn(len(VARIANTS))):
        world, data, hold, reference, init, shots, axes = child.spawn(7)
        draw,params,aux = source(task,variant,stage,np.random.default_rng(world))
        pool = draw(np.random.default_rng(data),s["train_events"],False)
        ref = draw(np.random.default_rng(hold),s["score_events"],True)
        independent = draw(np.random.default_rng(reference),len(ref),True)
        ref_cost = np.clip(1-abs(independent.conj()@ref.T)**2,0,1)
        ii,jj = linear_sum_assignment(ref_cost)
        for setting in STARTS:
            start = initial(task,setting,cfg["tickets"],pool.shape[1],np.random.default_rng(init))
            q = np.full(len(start),1/len(start))
            arms = {a:train(a,start,pool,task,ref,aux,(shots,axes),s,cfg) for a in ARMS}
            cases[variant+"-"+setting] = {"source":params,"initial":score(task,start[:,:,0],q,ref,aux),
                    "real_real_ot":float(ref_cost[ii,jj].mean()), "arms":arms}
    return cases
