"""Public benchmark distributions and frozen reference models. Batch states are rows."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

TASKS = ("cluster1", "cluster2", "noise", "phase", "circle")
SPECS = {
    "cluster1": ("cluster/n1", "cluster0Diff_n1*", 2, 100),
    "cluster2": ("cluster/n2", "cluster0Diff_n2*", 4, 100),
    "noise": ("noise", "corrNoiseDiff_n2*", 4, 500),
    "phase": ("phase", "tfimDiff_n4*", 16, 100),
    "circle": ("circle", "circleYDiff_n1*", 2, 500),
}
def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)

def haar(rng, n, d):
    return unit(rng.normal(size=(n,d)) + 1j*rng.normal(size=(n,d)))

def target(task, rng, n):
    d = SPECS[task][2]
    if task.startswith("cluster"):
        tail = rng.normal(size=(n,d-1)) + 1j*rng.normal(size=(n,d-1))
        return unit(np.column_stack((np.ones(n), (.08 if d==2 else .06)*tail)))
    if task == "circle":
        a = rng.uniform(0, 2*np.pi, n)
        return np.column_stack((np.cos(a), np.sin(a))).astype(complex)
    if task == "noise":
        base = np.sqrt([.1,.55,0,.35])*np.exp(1j*np.array([.8,1.7,0,2.4]))
        partner = np.where((rng.random(n)<.8)[:,None], base[::-1], base*[1,-1,-1,1])
        a = rng.uniform(-np.pi/3, np.pi/3, (n,1))
        return np.cos(a)*base - 1j*np.sin(a)*partner
    bits = np.arange(d)
    spins = 1-2*((bits[:,None] >> np.arange(4)) % 2)
    zz = -np.diag((spins[:,:-1]*spins[:,1:]).sum(1))
    flip = sum(np.eye(d)[bits ^ (1<<j)] for j in range(4))
    ham = zz - rng.uniform(.2,.4,(n,1,1))*flip
    return np.linalg.eigh(ham)[1][:,:,0].astype(complex)

def training(repo, task, rng):
    folder, pat, _, n = SPECS[task]
    path, = (Path(repo)/"data"/folder).glob(pat)
    pool = np.load(path, mmap_mode="r", allow_pickle=False)[0]
    return unit(np.array(pool[rng.choice(len(pool), n, replace=False)],dtype=complex))

def observable(task, x):
    if task.startswith("cluster"):
        values = abs(x[:,0])**2
    elif task == "noise":
        values = abs(x[:,2])**2
    elif task == "phase":
        mag = np.abs([1-i.bit_count()/2 for i in range(16)])
        values = abs(x)**2 @ mag
    else:
        values = (2*(x[:,0].conj()*x[:,1]).imag)**2
    return float(values.mean())

def score(task, x, ref):
    assert x.shape == ref.shape and np.max(abs(np.linalg.norm(x,axis=1)-1)) < 2e-5
    cost = np.clip(1-abs(x.conj() @ ref.T)**2,0,1)
    i,j = linear_sum_assignment(cost)
    return [float(cost[i,j].mean()),observable(task,x),observable(task,ref)]

def geometry(name, train, k, rng, n):
    i = rng.integers(len(train),size=n)
    if name == "replay":
        return train[i]
    if name == "neighbor":
        f = abs(train.conj() @ train.T)**2
        np.fill_diagonal(f,-1)
        neighbors = np.argpartition(-f,k-1,axis=1)[:,:k]
        y = train[neighbors[i,rng.integers(k,size=n)]]
        phase = (train[i].conj()*y).sum(1)
        y = y*np.exp(-1j*np.angle(phase))[:,None]
        a = rng.random((n,1))
        return unit((1-a)*train[i]+a*y)
    center = np.linalg.eigh(train.T @ train.conj())[1][:,-1]
    overlap = train @ center.conj()
    aligned = train*np.exp(-1j*np.angle(overlap))[:,None]
    r = np.arccos(np.clip(abs(overlap),0,1))
    tangent = (aligned-abs(overlap)[:,None]*center) / np.sinc(r[:,None]/np.pi)
    features = np.column_stack((tangent.real,tangent.imag))
    mean = features.mean(0)
    _,sigma,v = np.linalg.svd((features-mean)/np.sqrt(len(features)-1),full_matrices=False)
    fresh = mean + (rng.normal(size=(n,len(sigma)))*sigma) @ v
    d = len(center)
    w = fresh[:,:d]+1j*fresh[:,d:]
    r = np.linalg.norm(w,axis=1,keepdims=True)
    return unit(np.cos(r)*center+np.sinc(r/np.pi)*w)

@lru_cache(None)
def public_channels(repo,task):
    folder, _, d, _ = SPECS[task]
    folder = Path(repo)/"data"/folder
    path, = folder.glob("*params*.npy")
    params = np.load(path,allow_pickle=False)
    ancillas = 1 if task.startswith("cluster") else 2
    q = int(np.log2(d))+ancillas
    index = np.arange(1<<q)
    phase = np.where([sum(((a >> i)&3)==3 for i in range(q-1))%2 for a in index], -1., 1.)
    mats = []
    for step in params:
        # All possible joint outputs for each basis input with ancillas set to zero.
        u = np.eye(1<<q,d,dtype=complex)
        for block in step.reshape(-1,2,q):
            for i in range(q):
                ax,ay = block[:,i].astype(float)/2
                rx = np.array([[np.cos(ax),-1j*np.sin(ax)],[-1j*np.sin(ax),np.cos(ax)]])
                ry = np.array([[np.cos(ay),-np.sin(ay)],[np.sin(ay),np.cos(ay)]])
                tensor = np.moveaxis(u.reshape([2]*q+[d]),i,0)
                tensor = np.tensordot(ry@rx,tensor,axes=(1,0))
                u = np.moveaxis(tensor,0,i).reshape(-1,d)
            u *= phase[:,None]
        assert np.max(abs(u.conj().T@u-np.eye(d))) < 1e-8
        mats.append(u.reshape(1<<ancillas,d,d))
    return mats

def official_sample(repo,task,rng,n):
    d = SPECS[task][2]
    x = haar(rng,n,d)
    for op in reversed(public_channels(repo,task)):
        branches = np.einsum("aji,bi->baj",op,x,optimize=True)
        probs = (abs(branches)**2).sum(2).cumsum(1)
        probs[:,-1]=1
        chosen = (probs<rng.random((n,1))).sum(1)
        x = unit(branches[np.arange(n),chosen])
    return x

def archive(repo,task):
    folder = Path(repo)/"data"/SPECS[task][0]
    path, = folder.glob("*testGen*.npy")
    return np.load(path,mmap_mode="r",allow_pickle=False)

def verify_weights(repo,task):
    arc = archive(repo,task)
    worst = 0.
    for t in (0,len(arc)//2,len(arc)-2):
        x = unit(np.array(arc[t+1],complex))
        y = unit(np.array(arc[t],complex))
        branches = np.einsum("aji,bi->baj",public_channels(repo,task)[t],x,optimize=True)
        overlap = abs((branches*y[:,None,:].conj()).sum(2))**2
        best = (overlap/np.maximum((abs(branches)**2).sum(2),1e-30)).max(1)
        worst = max(worst,float(1-best.min()))
    if worst > 1e-5:
        raise ValueError(f"archived transitions inconsistent for {task}: {worst}")
    return worst
