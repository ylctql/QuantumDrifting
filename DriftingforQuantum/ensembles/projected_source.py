"""Six-qubit Bell-pair source, disjoint Pauli settings and finite joint records."""
from functools import lru_cache
from itertools import product

import numpy as np

from data import I, X, Y, Z


N, D = 3, 8
H = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2)
PAULI = dict(I=I, X=X, Y=Y, Z=Z)
EIGEN = dict(X=H, Y=np.diag([1, 1j]) @ H, Z=I)
ALL_SETTINGS = tuple(map("".join, product("XYZ", repeat=N)))
TEST = ("XXX","ZZZ","YYY","XYZ","YZX","ZXY","XXZ","ZZX","XYY")
VALID = ("XZX","ZXZ","YYX","ZYY")
TRAIN = tuple(s for s in ALL_SETTINGS if s not in TEST + VALID)
WORDS = tuple(map("".join, product("IXYZ", repeat=N)))


def kron(items):
    out = np.ones((1, 1))
    for item in items:
        out = np.kron(out, item)
    return out


OPS = np.stack([kron(PAULI[a] for a in w) for w in WORDS])
BITS = np.array(list(product((0,1), repeat=N)))
CZ = (-1.)**(BITS[:,0]*BITS[:,1]+BITS[:,1]*BITS[:,2])


def ryrz(y, z):
    c, s = np.cos(y/2), np.sin(y/2)
    return np.diag(np.exp(.5j*np.array([-z,z]))) @ np.array([[c,-s],[s,c]])


def target(params, basis, bell=False):
    # The ancilla outcome b is uniform; its conditional system ket is U|b>
    # or U H^tensor3|b>. Rows are kets, including complex phases.
    if bell:
        u = np.eye(D)
    else:
        t, v = params
        left = kron(ryrz(.25*(i+1)+(.65-.18*i)*t, -.45*v+.21*i) for i in range(N))
        right = kron(ryrz(-.42+.13*i+.48*v, .32*t-.19*i) for i in range(N))
        u = right @ (CZ[:,None]*left)
    return (u @ (kron([H]*N) if basis else np.eye(D))).T


def features(states, words):
    return np.einsum("bi,kij,bj->bk", states.conj(), OPS[[WORDS.index(w) for w in words]],
                     states, optimize=True).real


@lru_cache(None)
def meter(settings, full_only):
    words = settings if full_only else tuple(w for w in WORDS[1:] if any(
        all(a=="I" or a==b for a,b in zip(w,s)) for s in settings))
    rotations = np.stack([kron(EIGEN[a] for a in s).conj() for s in settings])
    weights = np.zeros((len(words), len(settings), D), dtype=np.int8)
    for k,w in enumerate(words):
        sign = 1-2*((BITS[:,[a!="I" for a in w]].sum(1))%2)
        for j,s in enumerate(settings):
            if all(a=="I" or a==b for a,b in zip(w,s)):
                weights[k,j] = sign
    return words, rotations, weights


def measure(states, settings, shots, rng, full_only=False, counts=None):
    """Every draw counts, including the random B outcome; independent record halves."""
    words, rotations, weights = meter(settings,full_only)
    if counts is None:
        prob = (np.abs(states[None]@rotations)**2/D).reshape(len(settings),-1)
        counts = np.array([[rng.multinomial(shots//2,p/p.sum()) for p in prob] for _ in range(2)])
        counts = counts.reshape(2,len(settings),D,D).astype(np.int32)
    hits = np.einsum("hsba,ksa->hbk",counts,weights)
    denom = np.einsum("hsb,ks->hbk",counts.sum(-1),np.abs(weights[:,:,0]))
    # Correct for a possibly empty label in a half-record using its known uniform prior.
    settings_per_word = np.abs(weights[:,:,0]).sum(1)
    seen = 1-(1-1/D)**(settings_per_word*(shots//2))
    halves = (hits/np.maximum(denom,1))/seen
    values = hits.sum(0)/np.maximum(denom.sum(0),1)
    cross = halves[0].T@halves[1]/D
    covariance = (cross+cross.T)/2
    return words, values, covariance, counts


def reconstruct(values, words):
    """Pure-state least-squares completion of unobserved Pauli coefficients."""
    ix = [WORDS.index(w) for w in words]
    coeff = np.zeros((D,len(WORDS)))
    coeff[:,0] = 1
    coeff[:,ix] = values
    for _ in range(8):
        _, vectors = np.linalg.eigh((coeff@OPS.reshape(len(WORDS),-1)).reshape(D,D,D)/D)
        states = vectors[:,:,-1]
        coeff = features(states,WORDS)
        coeff[:,ix] = values
    return states.copy()


def build_data(seed, shots, stages=("train","valid","test"), path=None):
    data, archive = {}, {}
    if path is not None and path.exists():
        with np.load(path) as f:
            archive = {k:f[k] for k in f.files}
    existing = bool(archive)
    for stage,count,settings in (("train",12,TRAIN),("valid",4,VALID),("test",8,TEST)):
        if stage not in stages:
            continue
        rng = np.random.default_rng([seed, ("train","valid","test").index(stage), 8107])
        params = rng.uniform(-1,1,(count,2))
        records = []
        for t in params:
            for basis in (0,1):
                truth = target(t,basis)
                key = f"{stage}-{len(records)}"
                words,values,cross,counts = measure(truth,settings,shots,rng,stage!="train",
                                                    archive[key] if existing else None)
                archive[key] = counts
                item = dict(cond=[*t,2*basis-1], moments=cross.diagonal().copy())
                if stage=="train":
                    item.update(states=reconstruct(values,words), mean=values.mean(0), cross=cross)
                elif stage=="test":
                    item.update(truth=truth, exact=(features(truth,TEST)**2).mean(0))
                records.append(item)
        data[stage] = records
    if path is not None and not existing:
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f,**archive)
        tmp.replace(path)
    return data


def check_source():
    from numpy.testing import assert_allclose
    z,x = (target([0.,0.],b,bell=True) for b in (0,1))
    assert_allclose([np.mean(features(z,("ZZZ","XXX"))**2,axis=0),
                     np.mean(features(x,("ZZZ","XXX"))**2,axis=0)], [[1,0],[0,1]],atol=1e-12)
    for b in (0,1):
        psi = target([.35,-.43],b)
        assert_allclose(psi.T@psi.conj()/D,np.eye(D)/D,atol=1e-12)
        words, rotations, weights = meter(TRAIN,False)
        prob = np.abs(psi[None]@rotations)**2
        values = np.einsum("sba,ksa->bk",prob,weights)/np.abs(weights[:,:,0]).sum(1)
        assert_allclose(values,features(psi,words),atol=1e-12)
    assert len(set(TRAIN+VALID+TEST))==27 and len(TRAIN)==14
