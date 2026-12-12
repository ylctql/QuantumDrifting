"""A shared re-uploading circuit on an ordered coupling graph (NATIVE-019).

Big-endian wires. One latent vector per random unitary, including all its replays.
The explicit gates and the fast batched simulator consume the same angle table.
"""
import numpy as np

from shared_circuits import rng_for, spins
from shared_training import BudgetEnd, screened_gradient
from reupload import TotalDevice


class GraphReupload:
    def __init__(self, n, layers=2, edges=None, dim=3, *, theta=None, rng=None):
        if any(type(k) is not int or k < 1 for k in (n, layers, dim)):
            raise ValueError("n, layers and dim must be positive integers")
        self.n, self.layers, self.dim = n, layers, dim
        self.edges = (tuple((i,i+1) for i in range(n-1)) if edges is None
                      else tuple((i,j) for i,j in edges))
        if (any(i==j or min(i,j)<0 or max(i,j)>=n for i,j in self.edges)
                or len({tuple(sorted(e)) for e in self.edges}) != len(self.edges)):
            raise ValueError("Each undirected edge must occur exactly once")
        self.width = 3*n+len(self.edges)
        self.positions = self.width*layers
        self.cx = 2*layers*len(self.edges)
        self.count = layers*(5*n+2*len(self.edges))
        # One slope per gate. Biases are present on X, Z and the parity RZ.
        self.route, self.cols = [], []
        offset = 0
        for l in range(layers):
            for p,sites in enumerate((range(n),range(n),range(n),[i for i,_ in self.edges])):
                for site in sites:
                    self.route.append((l+site+p%3)%dim)
                    size = 1 if p==0 else 2
                    self.cols.append(slice(offset,offset+size))
                    offset += size
        self.route = np.asarray(self.route)
        self.gain = np.array([c.stop-1 for c in self.cols])
        self.bias = np.flatnonzero(np.arange(self.positions)%self.width>=n)
        if theta is None:
            if rng is None:
                raise ValueError("Pass an explicit rng or saved parameters")
            scale = .2*np.sqrt((2*n+len(self.edges))/self.width)
            theta = rng.normal(0,scale,self.count)
            theta[self.gain[self.bias]] /= np.sqrt(2)
            theta[self.gain[self.bias]-1] /= np.sqrt(2)
        self.theta = np.array(theta,dtype=float,copy=True)
        if self.theta.shape != (self.count,) or not np.isfinite(self.theta).all():
            raise ValueError("Invalid re-uploading parameters")
        z = spins(n)
        self.signs = np.column_stack([z]+[z[:,i]*z[:,j] for i,j in self.edges])

    def latent(self,rng,count):
        return np.sqrt(3)*(2*rng.random((count,self.dim))-1)

    def angles(self,x):
        x = np.asarray(x,float)
        if x.ndim != 2 or x.shape[1]!=self.dim or not np.isfinite(x).all():
            raise ValueError("Expected one finite vector per event")
        a = x[:,self.route]*self.theta[self.gain]
        a[:,self.bias] += self.theta[self.gain[self.bias]-1]
        return a

    def gates(self,x):
        """Gate tuples for one standardized latent, in execution order."""
        for row in self.angles([x]).reshape(self.layers,self.width):
            for p,axis in enumerate(("ry","rx","rz")):
                for i in range(self.n):
                    yield axis,i,float(row[p*self.n+i])
            for (i,j),v in zip(self.edges,row[3*self.n:],strict=True):
                yield "cx",i,j
                yield "rz",j,float(v)
                yield "cx",i,j

    def unitary(self,a):
        """Batched implementation using the diagonal action of CX-RZ-CX."""
        n = self.n
        count = len(a)
        result = None
        for row in a.reshape(count,self.layers,self.width).transpose(1,0,2):
            y, x = row[:,:n].T/2, row[:,n:2*n].T/2
            cy,sy,cx,sx = np.cos(y),np.sin(y),np.cos(x),-1j*np.sin(x)
            local = np.stack((cx*cy+sx*sy,-cx*sy+sx*cy,
                              sx*cy+cx*sy,-sx*sy+cx*cy),axis=-1).reshape(n,count,2,2)
            mat = local[0]
            for site in local[1:]:
                mat = (mat[:,:,None,:,None]*site[:,None,:,None,:]).reshape(count,2*mat.shape[1],-1)
            mat *= np.exp(-.5j*(row[:,2*n:] @ self.signs.T))[:,:,None]
            result = mat if result is None else mat @ result
        return result

    def draw(self,rng,count):
        return self.unitary(self.angles(self.latent(rng,count)))

    def shifts(self,x,a,position):
        delta = np.zeros(self.positions)
        delta[position] = np.pi/2
        cols = self.cols[position]
        jac = x[:,self.route[position],None]
        if cols.stop-cols.start==2:
            jac = np.column_stack((np.ones(len(x)),jac))
        return cols,jac,(self.unitary(a+delta),self.unitary(a-delta))


class SuiteDevice(TotalDevice):
    def bill(self):
        b = super().bill()
        m = self._student
        k = {"bank":16*(m.n-1),"control":16*(m.n-1),"phase":0,"pauli":0,
             "mixed":2,"exchange":None}[self._teacher.family]
        uses = b["student"]+b["inverse"]
        b.update(teacher_cx=None if k is None else k*b["teacher"],
                 student_cx=m.cx*uses, encoding_gates=m.positions*uses)
        return b


def train(teacher,seed,config,cuts):
    rate,local,batch = config
    shots = 32//batch
    m = GraphReupload(teacher.n,rng=rng_for(*seed,19,1))
    initial = m.theta.tolist()
    latent,perm,screen = [rng_for(*seed,i) for i in (3,4,5)]
    pending = sorted(set(cuts),reverse=True)
    device = SuiteDevice(teacher,m,(*seed,2),pending[0])
    v,w = np.zeros(m.count),np.zeros(m.count)
    curve,steps = {},0

    def save(bill):
        curve[str(pending.pop())] = dict(theta=m.theta.tolist(),paid=bill,updates=steps)

    while pending:
        before = device.bill()
        if steps % m.positions==0:
            order = perm.permutation(m.positions)
        x = m.latent(latent,batch)
        a = m.angles(x)
        query = m.unitary(a)
        cols,jac,pair = m.shifts(x,a,order[steps%m.positions])
        try:
            grad = (screened_gradient(device,0,query,pair,shots,local,screen)
                    - screened_gradient(device,1,query,pair,shots,local,screen))
        except BudgetEnd:
            while pending:
                save(before)
            break
        paid = sum(device.reads)
        while pending and pending[-1]<paid:
            save(before)
        g = grad @ jac/batch
        v[cols] = .9*v[cols]+.1*g
        w[cols] = .999*w[cols]+.001*g*g
        t = steps//m.positions+1
        m.theta[cols] += rate*(v[cols]/(1-.9**t))/(np.sqrt(w[cols]/(1-.999**t))+1e-8)
        steps += 1
        if pending and pending[-1]==paid:
            save(device.bill())
    return dict(initial=initial,curve=curve,executed=device.bill())
