"""Public quenched Ising circuit, private source, and independently scored two-copy predictions."""
from functools import lru_cache
import numpy as np


def rng_for(*parts):
    return np.random.default_rng(np.random.SeedSequence(parts))


class Chain:
    def __init__(self, n, family):
        self.n = n
        self.dim = 2**n
        bits = (np.arange(self.dim)[:, None] >> np.arange(n)) & 1
        self.z = 1 - 2*bits
        bonds = self.z[:, :-1]*self.z[:, 1:]
        self.signs = np.column_stack((self.z, bonds)).T
        # A fixed public entangler and transverse kick before the variable Ising layer.
        base = np.exp(-.38j*bonds.sum(axis=1))/np.sqrt(self.dim)
        for j in range(n):
            base = np.cos(.34)*base - 1j*np.sin(.34)*base[np.arange(self.dim) ^ (1 << j)]
        self.base = base
        sites = np.arange(n)
        coordinates = np.linspace(-1, 1, 5)
        if family == "offset":
            self.grid = coordinates[:, None]
            self.centres = np.zeros((5, 2*n-1))
            self.centres[:, :n] = coordinates[:, None]*.95
        else:
            self.grid = np.array([(a,b) for a in coordinates for b in coordinates])
            a, b = self.grid.T
            left = np.tanh((sites-(n-1)/2)/1.2)
            fields = .95*a[:, None] + b[:, None]*left
            coupling = .40*b[:, None]*np.cos(np.pi*(sites[:-1]+.5)/n)
            self.centres = np.column_stack((fields, coupling))
        self.centres[:, n:] += .52
        self.jitter = np.r_[.15*np.cos(sites*.9), .08*np.ones(n-1)]
        self.flip = np.arange(self.dim)[None, :] ^ (1 << sites[:, None])
        # Each shot chooses a public common X, Y or Z basis on all sites.
        h = np.array([[1, 1], [1, -1]])/np.sqrt(2)
        self.transforms = []
        for gate in (h, h @ np.diag([1,-1j]), np.eye(2)):
            mat = gate
            for _ in range(1,n):
                mat = np.kron(mat,gate)
            self.transforms.append(mat)

    def states(self, angles):
        return self.base*np.exp(-.5j*(angles @ self.signs))

    def bloch(self, states):
        cross = states.conj()[:, None, :]*states[:, self.flip]
        x = cross.real.sum(axis=2)
        y = (cross.imag*self.z.T[None]).sum(axis=2)
        z = (abs(states)**2) @ self.z
        return np.stack((x,y,z),axis=2).reshape(len(states),3*self.n)

    def prior(self, family, rng):
        if family == "offset":
            w = np.zeros(len(self.grid))
            w[rng.integers(len(w))] = 1
            return w
        def bump(centre, scale):
            return np.exp(-.5*np.sum(((self.grid-centre)/scale)**2,axis=1))
        centre = rng.uniform(-.85,.85,2)
        if family == "correlated":
            w = bump(centre,rng.uniform(.35,.7,2))
        else:
            # Two displaced domains with independent widths and nonvanishing mass.
            other = -centre + rng.uniform(-.25,.25,2)
            v = rng.uniform(.3,.7)
            p, q = bump(centre,.28), bump(other,.30)
            w = v*p/p.sum() + (1-v)*q/q.sum()
        return w/w.sum()

    def quadrature(self, order):
        nodes, mass = np.polynomial.legendre.leggauss(order)
        angles = self.centres[:,None,:] + nodes[None,:,None]*self.jitter
        return self.states(angles.reshape(-1,angles.shape[-1])), mass/2

    def draw(self, weights, rng, count):
        idx = rng.choice(len(weights),count,p=weights)
        return self.states(self.centres[idx]+rng.uniform(-1,1,(count,1))*self.jitter)


def moments(features, weights=None):
    if weights is None:
        weights = np.full(len(features),1/len(features))
    return weights @ features, (features.T*weights) @ features


def oracle_reference(chain,weights,k,score):
    """Feasible K-branch witness using simulator truth, isolated from all estimators."""
    states,mass = chain.quadrature(6)
    f = chain.bloch(states)
    dictionary = np.column_stack((f,(f[:,:,None]*f[:,None,:]).reshape(len(f),-1)/np.sqrt(f.shape[1])))
    target = np.outer(weights,mass).ravel() @ dictionary
    total = np.zeros_like(target)
    selected = []
    for j in range(k):
        idx = np.argmin(np.sum((total+dictionary-(j+1)*target)**2,axis=1))
        total += dictionary[idx]
        selected.append(idx)
    return score.errors(*moments(f[selected]))[2][0]


class Score:
    def __init__(self, chain, weights, rng, panel_size):
        self.panels = []
        for _ in range(3):
            directions = rng.normal(size=(2,panel_size,3))
            directions /= np.linalg.norm(directions,axis=2,keepdims=True)
            first = rng.integers(chain.n,size=panel_size)
            second = (first + rng.integers(1,chain.n,size=panel_size))%chain.n
            a, b = np.zeros((2,panel_size,3*chain.n))
            for vec, axis, site in zip((a,b),directions,(first,second)):
                vec[np.arange(panel_size)[:,None],site[:,None]*3+np.arange(3)] = axis
            self.panels.append((a,b))
        predictions = []
        for order in (6,12):
            states, mass = chain.quadrature(order)
            mean, second = moments(chain.bloch(states), np.outer(weights,mass).ravel())
            predictions.append(self.predict(mean,second))
        if np.max(abs(predictions[0]-predictions[1]))>1e-8:
            raise ValueError("Increase private scoring quadrature")
        self.truth = predictions[1]

    def predict(self, mean, second):
        out = []
        for a,b in self.panels:
            ma, mb = a@mean, b@mean
            joint = ((a@second)*b).sum(axis=1)
            out.append([(1+ma+mb+joint)/4, (joint-ma*mb)/4, (1+ma)/2])
        return np.asarray(out)

    def errors(self, mean, second):
        return np.sqrt(np.mean((self.predict(mean,second)-self.truth)**2,axis=2)).tolist()


@lru_cache(maxsize=4)
def public_library(n, family):
    chain = Chain(n,family)
    states, mass = chain.quadrature(6)
    probabilities = np.stack([abs(states @ u.T)**2 for u in chain.transforms],axis=1)
    # event, quadrature, basis, complete bitstring
    likelihood = probabilities.reshape(len(chain.grid),len(mass),3,chain.dim)
    features = chain.bloch(states).reshape(len(chain.grid),len(mass),3*n)
    means = np.einsum("q,cqi->ci",mass,features)
    second = np.einsum("q,cqi,cqj->cij",mass,features,features)
    return chain, mass, likelihood, means, second
