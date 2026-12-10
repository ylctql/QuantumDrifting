"""Shot-matched Born-machine experiment. Run: python experiment.py [--workers 6]

The simulator exposes samples to the optimizer. Probability vectors are reserved
for sampling, scoring checkpoints and the explicitly labelled oracle controls.
"""
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
import argparse
import csv
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
from numba import njit

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
METHODS = ("drift", "mmd", "sinkhorn", "ratio")
TASKS = ("modes", "parity")
STEPS, BATCH, TRAIN_SIZE = 80, 256, 4096
TRAIN_SEEDS = (101, 102, 103)
TEST_SEEDS = tuple(range(501, 517))
LEARNING_RATES = (.035, .09)
CHECKPOINTS = (0, 5, 10, 20, 40, 60, 80)
PROTOCOL = dict(primary="true TV at 81920 training shots", steps=STEPS, shots_per_step=1024,
    train_set_size=TRAIN_SIZE, real_batch=BATCH, model_batch=BATCH,
    tuning=dict(n=6, seeds=TRAIN_SEEDS, rates=LEARNING_RATES, scales=[0,1],
                selection="lowest mean final TV separately by task and method; transfer unchanged to n=8"),
    paired_test_seeds=TEST_SEEDS, probability_access="sampling and scoring only, except oracle",
    tasks=TASKS, methods=METHODS, sizes=[6,8], checkpoints=CHECKPOINTS,
    criteria="For at least one task at both sizes: >=20% lower mean final TV than both primary baselines, paired 95% bootstrap intervals for both raw improvements exclude zero; on the other task at both sizes no more than .03 higher mean TV than the better baseline.",
    controls="same hyperparameters: exact expectations and full empirical data vs finite shots; parity-aware geometry for every method at 8 qubits; first 8 paired test seeds in controls",
    resources="Shift shots = (1024-256)/(4*n) per shifted circuit. Training samples are classical; validation/tuning and oracle resources reported separately.")


def wiring(n, task=None):
    gates = [(0,i) for i in range(1,n-1)] + [(i,n-1) for i in range(n-1)]
    if task=="blocks":
        gates = [(start,i) for start in (0,n//2) for i in range(start+1,start+n//2)]
    mapping = np.arange(1 << n)
    for control, target in gates:
        mapping ^= ((mapping >> control) & 1) << target
    return mapping


@njit(cache=True)
def rotate(state, bit, angle):
    offset = 1 << bit
    c, s = np.cos(angle/2), np.sin(angle/2)
    for base in range(0, len(state), 2*offset):
        for i in range(base,base+offset):
            a, b = state[i], state[i+offset]
            state[i], state[i+offset] = c*a-s*b, s*a+c*b


@njit(cache=True)
def born(theta, mapping):
    n = len(theta)//2
    state = np.zeros(len(mapping))
    state[0] = 1
    for i in range(n):
        rotate(state, i, theta[i])
    entangled = np.empty_like(state)
    for i in range(len(state)):
        entangled[mapping[i]] = state[i]
    for i in range(n):
        rotate(entangled, i, theta[n+i])
    return entangled**2


@njit(cache=True)
def shift_gradient(theta, mapping, witness, uniforms, exact):
    gradient = np.empty_like(theta)
    for j in range(len(theta)):
        val = 0.
        for k in range(2):
            shifted = theta.copy()
            sign = 1 - 2*k
            shifted[j] += sign*np.pi/2
            probabilities = born(shifted, mapping)
            if exact:
                mean = np.dot(probabilities, witness)
            else:
                cdf = np.cumsum(probabilities)
                cdf[-1] = 1.
                mean = 0.
                for u in uniforms[j,k]:
                    mean += witness[np.searchsorted(cdf, u)]
                mean /= uniforms.shape[2]
            val += .5*sign*mean
        gradient[j] = val
    return gradient


@lru_cache(maxsize=None)
def geometry(n, aware, scale):
    ids = np.arange(1 << n)
    weight = np.array([int(x).bit_count() for x in ids])
    ham = weight[ids[:,None]^ids]
    dist = ham + (n * (ham%2) if aware else 0)
    widths = ((.35,1.,2.5), (.75,2.,5.))[scale]
    kernel = np.mean([np.exp(-dist/b) for b in widths], axis=0)
    flip = (.10,.22)[scale]
    smooth = (flip/(1-flip))**dist
    smooth /= smooth[0].sum()
    eps = (.12,.32)[scale]
    ot_kernel = np.exp(-dist/(n*eps))
    neighbors = ids[:,None] ^ (1 << np.arange(n))
    return kernel, smooth, ot_kernel, eps, neighbors


def field(q, p, smooth, neighbors):
    floor = .05/len(q)
    score = np.log(smooth@p+floor)-np.log(smooth@q+floor)
    rates = np.maximum(score[neighbors]-score[:,None], 0.)/neighbors.shape[1]
    outflow = q[:,None]*rates
    change = np.bincount(neighbors.ravel(), weights=outflow.ravel(), minlength=len(q)) - outflow.sum(axis=1)
    return score, change


def scaling(q,p,kernel):
    # Dual scalings for entropic OT with the KL(q x p) reference.
    rows, cols = np.flatnonzero(q), np.flatnonzero(p)
    a, b = q[rows], p[cols]
    sub = np.ascontiguousarray(kernel[np.ix_(rows,cols)])
    sub_t = np.ascontiguousarray(sub.T)
    v = np.ones(len(b))
    for it in range(250):
        u = 1/(sub@(b*v))
        v = 1/(sub_t@(a*u))
        if it%5==4 and np.max(np.abs(u*(sub@(b*v))-1)) < 1.e-7:
            break
    return kernel[:,cols]@(b*v)


def witness(method, q, p, geo):
    kernel, smooth, ot_kernel, eps, neighbors = geo
    if method=="mmd":
        return kernel@(p-q)
    if method=="sinkhorn":
        cross, own = scaling(q,p,ot_kernel), scaling(q,q,ot_kernel)
        return eps*(np.log(cross)-np.log(own))
    score, change = field(q,p,smooth,neighbors)
    if method=="ratio":
        return score
    if method=="drift_weighted":
        return smooth.T@((smooth@change)/(smooth@q+.05/len(q)))
    if method!="drift":
        raise ValueError(method)
    return kernel@change


def target(n, task, mapping):
    hidden = np.full(n,.065)
    hidden[0] = .30
    if task=="parity":
        hidden[:] = .5
        hidden[-1] = 0.
    readout = np.zeros(n)
    if task=="blocks":
        hidden[n//2]=.24
        readout = np.array([.42 if i%2==0 else -.30 for i in range(n)])
    angles = np.r_[2*np.arcsin(np.sqrt(hidden)),readout]
    # An independent classical specification allows an expressivity check.
    labels = np.arange(1 << n)
    bits = (labels[:,None] >> np.arange(n)) & 1
    p = np.empty(len(labels))
    p[mapping] = np.prod(np.where(bits,hidden,1-hidden),axis=1)
    if task=="blocks":
        layer = np.ones((1,1))
        for t in readout:
            c,s=np.cos(t/2),np.sin(t/2)
            layer=np.kron([[c,-s],[s,c]],layer)
        p=(layer@np.sqrt(p))**2
    assert np.max(np.abs(born(angles,mapping)-p)) < 1.e-12
    return p


def empirical(samples, d):
    return np.bincount(samples,minlength=d)/len(samples)


def initial(n, seed):
    rng = np.random.default_rng(seed)
    return np.r_[rng.normal(np.pi/2,.20,n),rng.normal(0,.15,n)]


def simulate(job):
    stage,n,task,method,seed,lr,scale,exact,aware = job
    mapping = wiring(n,task)
    theta = initial(n,seed)
    p = target(n,task,mapping)
    real_rng, model_rng, shift_rng = [np.random.default_rng(k) for k in
        np.random.SeedSequence([n,seed, (TASKS+("blocks",)).index(task),2000]).spawn(3)]
    data = real_rng.choice(len(p),size=TRAIN_SIZE,p=p)
    fixed = empirical(data,len(p))
    geo = geometry(n,aware,scale)
    weight = np.array([int(x).bit_count() for x in range(len(p))])
    mode_region = (weight>n/2) + .5*(weight==n/2)
    first, second = np.zeros_like(theta), np.zeros_like(theta)
    rows = []
    for step in range(STEPS+1):
        q = born(theta,mapping)
        if step in CHECKPOINTS:
            row = dict(stage=stage,n=n,task=task,method=method,seed=seed,lr=lr,scale=scale,step=step,
                shots=0 if exact else step*1024,tv=.5*np.abs(p-q).sum(),even=q[weight%2==0].sum(),
                mode_mass=q@mode_region,target_mode_mass=p@mode_region,
                peak_0=q[0],peak_1=q[-1],target_peak_0=p[0],target_peak_1=p[-1])
            rows.append(row)
        if step==STEPS:
            break
        if exact:
            q_batch,p_batch = q,fixed
            draws = np.empty((0,0,0))
        else:
            q_batch = empirical(model_rng.choice(len(q),size=BATCH,p=q),len(q))
            p_batch = empirical(data[real_rng.integers(TRAIN_SIZE,size=BATCH)],len(q))
            draws = shift_rng.random((2*n,2,(1024-BATCH)//(4*n)))
        w = witness(method,q_batch,p_batch,geo)
        g = shift_gradient(theta,mapping,w-w.mean(),draws,exact)
        t = step+1
        first = .9*first + .1*g
        second = .999*second + .001*g*g
        step_lr = lr
        if stage.endswith("_cos"):
            step_lr *= .1 + .45*(1+math.cos(math.pi*step/(STEPS-1)))
        theta += step_lr*(first/(1-.9**t))/(np.sqrt(second/(1-.999**t))+1.e-8)
    return rows


def tests():
    n=4
    mapping=wiring(n)
    theta=initial(n,88)
    q=born(theta,mapping)
    # Independent dense matrix evaluation for the little-endian gate convention.
    def layer(angles):
        mat=np.ones((1,1))
        for t in angles:
            c,s=np.cos(t/2),np.sin(t/2)
            mat=np.kron([[c,-s],[s,c]],mat)
        return mat
    vec=(layer(theta[:n])[:,0])[np.argsort(mapping)]
    assert np.max(np.abs((layer(theta[n:])@vec)**2-q))<1.e-12
    p=target(n,"modes",mapping)
    geo=geometry(n,False,0)
    _, change=field(q,p,geo[1],geo[-1])
    assert abs(change.sum())<1.e-13
    assert np.max(np.abs(field(q,q,geo[1],geo[-1])[1]))<1.e-12
    assert np.min(q+.01*change)>=0
    true_grad=shift_gradient(theta,mapping,witness("mmd",q,p,geo),np.empty((0,0,0)),True)
    def half_mmd(t):
        diff=born(t,mapping)-p
        return .5*diff@geo[0]@diff
    delta=1.e-5
    fd=np.array([(half_mmd(theta-e*delta)-half_mmd(theta+e*delta))/(2*delta) for e in np.eye(2*n)])
    assert np.max(np.abs(true_grad-fd))<1.e-8
    def cost(a,b):
        h=geo[2]
        v=np.ones_like(b)
        for _ in range(800):
            u=1/(h@(b*v))
            v=1/(h.T@(a*u))
        return geo[3]*(a@np.log(u)+b@np.log(v))
    def sh(a):
        return cost(a,p)-.5*cost(a,a)-.5*cost(p,p)
    direction=np.linspace(-1,1,len(p)); direction/=np.abs(direction).sum()
    numerical=(sh(q-delta*direction)-sh(q+delta*direction))/(2*delta)
    assert abs(numerical-witness("sinkhorn",q,p,geo)@direction)<3.e-6
    draws=np.random.default_rng(444).random((2*n,2,8192))
    sampled=shift_gradient(theta,mapping,witness("mmd",q,p,geo),draws,False)
    assert np.max(np.abs(sampled-true_grad))<.01
    for size,task in product([6,8],TASKS):
        target(size,task,wiring(size))
    return "passed: circuit vs dense matrices; targets representable; flux conservation and fixed point; MMD and Sinkhorn derivatives; shot gradient sanity"


def batch(pool,jobs,filename,stage):
    path=OUT/filename
    start=time.monotonic()
    done={}
    if path.exists():
        with path.open(encoding="utf-8",newline="") as f:
            for r in csv.DictReader(f):
                key=(r["stage"],int(r["n"]),r["task"],r["method"],int(r["seed"]),float(r["lr"]),int(r["scale"]))
                done.setdefault(key,[]).append(r)
    complete={k for k,v in done.items() if sorted(int(r["step"]) for r in v)==list(CHECKPOINTS)}
    pending=[j for j in jobs if j[:7] not in complete]
    total=len(jobs); finished=total-len(pending)
    print(f"{stage} {finished}/{total}; starting",flush=True)
    if len(complete)!=len(done):
        rows=[r for k in complete for r in done[k]]
        with path.open("w",newline="",encoding="utf-8") as f:
            if rows:
                writer=csv.DictWriter(f,fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    futures=[pool.submit(simulate,j) for j in pending]
    last=0.
    with path.open("a",newline="",encoding="utf-8") as f:
        for fut in as_completed(futures):
            rows=fut.result()
            writer=csv.DictWriter(f,fieldnames=rows[0])
            if f.tell()==0:
                writer.writeheader()
            writer.writerows(rows); f.flush()
            finished+=1
            elapsed=time.monotonic()-start
            if elapsed-last>(.75 if sys.stdout.isatty() else 15) or finished==total:
                newly=finished-(total-len(pending))
                eta=elapsed*(total-finished)/newly
                print(f"{stage} {finished}/{total} | elapsed {elapsed:.0f}s | ETA {eta:.0f}s",
                      end="\r" if sys.stdout.isatty() and finished<total else "\n",flush=True)
                last=elapsed


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    status=tests(); print(status,flush=True)
    if args.check:
        return
    protocol_path=OUT/"protocol.json"
    serialized=json.dumps(PROTOCOL,indent=2)
    if protocol_path.exists() and protocol_path.read_text()!=serialized:
        raise RuntimeError("Stored protocol differs; use a fresh results directory.")
    protocol_path.write_text(serialized)
    tune=[("tune",6,t,m,s,lr,k,False,False) for t,m,s,lr,k in product(TASKS,METHODS,TRAIN_SEEDS,LEARNING_RATES,(0,1))]
    with ProcessPoolExecutor(args.workers) as pool:
        batch(pool,tune,"tuning.csv","Tuning")
        with (OUT/"tuning.csv").open(newline="") as f:
            last=[r for r in csv.DictReader(f) if int(r["step"])==STEPS]
        chosen={}
        for task,method in product(TASKS,METHODS):
            def score(pair):
                lr,k=pair
                return np.mean([float(r["tv"]) for r in last if r["method"]==method and r["task"]==task and float(r["lr"])==lr and int(r["scale"])==k])
            chosen[task,method]=min(product(LEARNING_RATES,(0,1)),key=score)
        (OUT/"chosen.json").write_text(json.dumps({f"{t}/{m}":v for (t,m),v in chosen.items()},indent=2))
        jobs=[("main",n,t,m,s,*chosen[t,m],False,False) for n,t,m,s in product((6,8),TASKS,METHODS,TEST_SEEDS)]
        batch(pool,jobs,"main.csv","Paired tests")
        controls=[("oracle",n,t,m,s,*chosen[t,m],True,False) for n,t,m,s in product((6,8),TASKS,METHODS,TEST_SEEDS[:8])]
        controls += [("aware",8,"parity",m,s,*chosen["parity",m],False,True) for m,s in product(METHODS,TEST_SEEDS[:8])]
        batch(pool,controls,"controls.csv","Mechanism controls")
    print("Completed all scheduled runs.",flush=True)


if __name__=="__main__":
    try:
        main()
    except (KeyboardInterrupt,Exception) as exc:
        print(f"Stopped: {type(exc).__name__} {exc}. Finished trials are saved.",flush=True)
        raise
