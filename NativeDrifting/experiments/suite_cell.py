"""One independent finite-copy three-arm comparison on a registered suite task."""
import json
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

import benchmark_collisions as base
from collision_sampling import Bill
from collision_training import METHODS, accounts, calibration, check_accounts
from suite_sources import DIM, bloch, diagnostics, draw, matching, octahedron


def train_subset(method,start,pool,s,rng):
    # Each mini-batch updates two tickets, always drawing Q anchors from all 12.
    # This keeps four-qubit target-copy checkpoints within the registered slack.
    bases = start.copy()
    k,d,_ = bases.shape
    bills = [Bill(),Bill()]
    gain = calibration(s)[method]
    points = []
    steps = shots = 0
    while len(points)<len(s["budgets"]):
        before = accounts(method,shots,*bills)
        used = before["P"]["copies"]
        target = s["budgets"][len(points)]
        repeats = 1 if target-used < 18000 else s["repeats"]
        if steps % (k//2) == 0:
            order = rng.permutation(k).reshape(-1,2)
        chosen = order[steps%(k//2)]
        ticket, axis, imag, _ = np.indices((2,d-1,2,repeats)).reshape(4,-1)
        model = bases[:,:,0]
        x = model[chosen[ticket]]
        v = bases[chosen[ticket],:,axis+1]*(1j**imag)[:,None]
        if method=="serial":
            rho = base.projector(x)
            for side,source,bill in ((1,pool,bills[0]),(-1,model,bills[1])):
                for phase in (-1,1):
                    anchor = base.accepted(source,x,rng,s["bandwidth"],bill)
                    rho = base.collision(rho,x,anchor,phase,-phase*side*s["serial_angle"])
            multiplier = gain
        else:
            side = rng.choice([-1,1],len(x))
            anchor = np.empty_like(x)
            for sign,source,bill in ((1,pool,bills[0]),(-1,model,bills[1])):
                mask = side==sign
                anchor[mask] = base.accepted(source,x[mask],rng,s["bandwidth"],bill)
            if method=="single":
                phase = rng.choice([-1,1],len(x))
                rho = base.collision(base.projector(x),x,anchor,phase,-phase*side*s["single_angle"])
                multiplier = gain
            else:
                rho = base.projector(anchor)
                multiplier = 2*side
        bits = multiplier*base.measure_tangent(rho,x,v,rng)
        g = bits.reshape(2,d-1,2,repeats).mean(axis=3)/2
        direction = g[:,:,0]+1j*g[:,:,1]
        shots += len(x)
        if bills[0].tests+bills[0].anchors > target:
            points.append((target,bases.copy(),before,steps))
        rate = s["learning_rate"]/(1+used/s["budgets"][-1])
        bases[chosen] = base.rotate(bases[chosen],rate*repeats/s["repeats"]*direction)
        steps += 1
        if steps > s["step_limit"]:
            raise ValueError("Registered step limit exceeded")
    return points,accounts(method,shots,*bills)


def six_start(task):
    q = np.repeat(octahedron(22.5 if task=="six22" else 45),2,axis=0)
    v = np.column_stack((-q[:,1].conj(),q[:,0].conj()))
    return np.stack([q,v],axis=-1)


def frozen_six(task,s):
    # Compute the analytic mean gradient read by each implementation; independent
    # anchors allow the four average channels to compose for the serial teacher.
    q = six_start(task)[:,:,0]
    def mixture(pool):
        weights = np.exp(s["bandwidth"]*(abs(q.conj()@pool.T)**2-1))
        return np.einsum("ij,jab->iab",weights/weights.sum(axis=1,keepdims=True),base.projector(pool))
    x = base.projector(q)
    p,m = mixture(octahedron()),mixture(q)
    def channel(rho,source,phase,angle):
        unitary = np.eye(2)+(1j*phase-1)*x
        sigma = unitary@source@unitary.conj().swapaxes(1,2)
        c,t = np.cos(angle),np.sin(angle)
        return c*c*rho+t*t*sigma-1j*c*t*(sigma@rho-rho@sigma)
    serial,single = x.copy(),np.zeros_like(x)
    for side,source in ((1,p),(-1,m)):
        for phase in (-1,1):
            serial = channel(serial,source,phase,-side*phase*s["serial_angle"])
            single += channel(x,source,phase,-side*phase*s["single_angle"])/4
    gain = calibration(s)
    def tangent(a):
        return x@a+a@x-2*x@a@x
    vectors = [tangent(a) for a in (gain["serial"]*serial,gain["single"]*single,p-m)]
    norms = {k:np.linalg.norm(a,axis=(1,2)).max().item() for k,a in zip(METHODS,vectors)}
    if np.max(abs(vectors[1]-vectors[2]))>1e-12 or (task=="six45" and max(norms.values())>1e-12):
        raise ValueError("Analytic frozen-field identity failed")
    if task=="six22" and norms["direct"]<1e-4:
        raise ValueError("Weak-field positive control failed")
    return norms


def offline_prototypes(pool,k):
    # Privileged diagnostic: fit 12 equal-mass states using training vectors.
    size = len(pool)//k
    x = pool[:size*k]
    centers = x[np.arange(k)*size].copy()
    for _ in range(4):
        _,cols = linear_sum_assignment(np.repeat(1-abs(x.conj()@centers.T)**2,size,axis=1))
        for j in range(k):
            a = x[cols//size==j]
            centers[j] = np.linalg.eigh(a.T@a.conj())[1][:,-1]
    return centers


def evaluate(s,cell):
    task = cell["task"]
    if task in ("circle","noise"):
        return base.evaluate(s,cell)
    streams = [np.random.default_rng(v) for v in np.random.SeedSequence(cell["seed"]).spawn(7)]
    six = task.startswith("six")
    if six:
        pool = octahedron()
        start = six_start(task)
        ref = [np.repeat(pool,2,axis=0)]
        labels = [np.arange(12)]
        real = 0.
    else:
        def sample(rng,n,hold):
            return draw(task,rng,n,cell["stage"],hold)
        pool = sample(streams[0],s["train_events"],False)
        start = base.initial_bases(streams[1],s["tickets"],DIM[task])
        ref = [sample(streams[2],s["score_events"],True) for _ in range(s["score_batches"])]
        labels = streams[3].integers(s["tickets"],size=(len(ref),s["score_events"]))
        real = float(np.mean([matching(sample(streams[2],len(y),True),y) for y in ref]))

    def score(states):
        rows = [dict(ot=matching(states[idx],y),**diagnostics(task,states[idx],y)) for idx,y in zip(labels,ref)]
        return {key:float(np.mean([r[key] for r in rows])) for key in rows[0]}

    initial = score(start[:,:,0])
    result = {"initial":initial,"real_to_real_ot":real,"curves":{},"audit":{}}
    if six:
        result["frozen_tangent_max_hs"] = frozen_six(task,s)
    else:
        result["offline_12_state_ot"] = score(offline_prototypes(pool,s["tickets"]))["ot"]
    valid = True
    for m,rng in zip(METHODS,streams[4:]):
        run = base.train if six else train_subset
        points,end = run(m,start,pool,s,rng)
        result["audit"][m] = end
        valid &= check_accounts(m,end)
        curve = []
        for limit,b,bill,steps in points:
            states = b[:,:,0]
            values = score(states)
            if six:
                values["displacement"] = float(np.mean(1-abs(base.inner(start[:,:,0],states))**2))
                values["improved_by_002"] = float(initial["ot"]-values["ot"]>=.02)
            valid &= bool(np.max(abs(b.conj().swapaxes(1,2)@b-np.eye(DIM[task]))) < 1e-8
                          and check_accounts(m,bill) and 0<=bill["P"]["copies"]<=limit and steps>0)
            curve.append(dict(budget=limit,step=steps,train=bill,**values))
        result["curves"][m] = curve
    result["metrics"] = {"accounting_error":int(not valid)}
    return result


if __name__ == "__main__":
    request = json.load(sys.stdin)
    print(json.dumps(evaluate(request["settings"],request["cell"]),allow_nan=False))
