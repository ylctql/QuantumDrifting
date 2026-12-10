"""Fit local projective charts and compare the update rules with identical access."""
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from bench_data import unit
from models import overlaps,register_teacher

def chart_stats(data,k):
    n,d = data.shape
    seeds = [0]
    distance = np.ones(n)
    for _ in range(1,k):
        distance = np.minimum(distance,1-abs(data@data[seeds[-1]].conj())**2)
        seeds.append(int(distance.argmax()))
    centers = data[seeds].copy()
    principal = lambda points: np.linalg.eigh(points.T@points.conj())[1][:,-1]
    for _ in range(12):
        assignment = (abs(data@centers.conj().T)**2).argmax(1)
        centers = np.stack([principal(data[assignment==j]) if (assignment==j).any() else c
                            for j,c in enumerate(centers)])
    weights,origins,means,bases = [],[],[],[]
    for j,center in enumerate(centers):
        pts = data[assignment==j]
        if not len(pts): continue
        phase = pts@center.conj()
        aligned = pts*np.exp(-1j*np.angle(phase))[:,None]
        angle = np.arccos(np.clip(abs(phase),0,1))
        tangent = (aligned-abs(phase)[:,None]*center)/np.sinc(angle[:,None]/np.pi)
        mean = tangent.mean(0)
        residual = tangent-mean
        real = np.column_stack((residual.real,residual.imag))
        _,sv,v = np.linalg.svd(real,full_matrices=False)
        total = (sv**2).sum()
        rank = 0 if total<1e-22 else min(6,int(np.searchsorted(np.cumsum(sv**2),.995*total)+1))
        basis = np.zeros((6,d),complex)
        basis[:rank] = (v[:rank,:d]+1j*v[:rank,d:])*(sv[:rank,None]/np.sqrt(max(1,len(pts)-1)))
        weights.append(len(pts)/n);origins.append(center);means.append(mean);bases.append(basis)
    return np.cumsum(weights),np.array(origins),np.array(means),np.array(bases)

class ChartGenerator(torch.nn.Module):
    def __init__(self,stats):
        super().__init__()
        for name,a in zip(("cumulative","centers","means","basis"),stats,strict=True):
            dtype=torch.complex64 if np.iscomplexobj(a) else torch.float32
            self.register_buffer(name,torch.tensor(a,dtype=dtype))
        self.theta = torch.nn.Parameter(torch.zeros(len(self.centers),3,6))
    def forward(self,z):
        label = torch.searchsorted(self.cumulative,torch.special.ndtr(z[:,0]).contiguous()).clamp_max(len(self.centers)-1)
        offset,scale,shape = self.theta[label].unbind(1)
        coords = offset+scale.clamp(-3,3).exp()*z[:,1:]+shape*torch.tanh(1.5*z[:,1:])
        tangent = self.means[label]+(coords[:,:,None]*self.basis[label]).sum(1)
        r = torch.linalg.vector_norm(tangent,dim=1,keepdim=True)
        return torch.cos(r)*self.centers[label]+torch.sinc(r/np.pi)*tangent

def fit(arm,beta,stats,data,seed,stops):
    model=ChartGenerator(stats)
    if arm=="frozen":
        yield 0,model
        return
    ydata=torch.tensor(data,dtype=torch.complex64)
    opt=torch.optim.Adam(model.parameters(),lr=.015)
    rng=torch.Generator().manual_seed(seed+2131)
    for i in range(1,max(stops)+1):
        x=model(torch.randn(40,7,generator=rng))
        with torch.no_grad(): q=model(torch.randn(40,7,generator=rng))
        y=ydata[torch.randperm(len(ydata),generator=rng)[:40]]
        fp=overlaps(x,y)
        if arm=="ot":
            _,j=linear_sum_assignment(-fp.detach().numpy())
            loss=-fp[torch.arange(len(x)),j].mean()
        else:
            a,b=beta*(fp-1),beta*(overlaps(x,q)-1)
            if arm=="register":
                with torch.no_grad():
                    teacher=register_teacher(x.detach(),y,q,a.detach(),b.detach(),.06)
                loss=-(x.conj().unsqueeze(1)@teacher@x.unsqueeze(2)).real.mean()
            elif arm=="mmd":
                loss=(b.exp()-a.exp()).mean()
            else:
                loss=(b.logsumexp(1)-a.logsumexp(1)).mean()
        opt.zero_grad();loss.backward();opt.step()
        if i in stops: yield i,model

def draw(model,rng,n):
    with torch.no_grad():
        return model(torch.tensor(rng.normal(size=(n,7)),dtype=torch.float32)).numpy().astype(complex)

def physics(task,data,rng,n):
    if task.startswith("cluster"):
        rat=data[:,1:]/data[:,:1]
        scale=np.sqrt(np.mean(abs(rat)**2)/2)
        new=rng.normal(size=(n,rat.shape[1]))+1j*rng.normal(size=(n,rat.shape[1]))
        return unit(np.column_stack((np.ones(n),scale*new)))
    if task=="circle":
        cross=data[:,0].conj()*data[:,1]
        vectors=np.column_stack((2*cross.real,2*cross.imag,abs(data[:,0])**2-abs(data[:,1])**2))
        plane=np.linalg.svd(vectors,full_matrices=False)[2][:2]
        a=rng.uniform(0,2*np.pi,n)
        v=np.column_stack((np.cos(a),np.sin(a)))@plane
        theta=np.arccos(np.clip(v[:,2],-1,1))
        return np.column_stack((np.cos(theta/2),np.exp(1j*np.arctan2(v[:,1],v[:,0]))*np.sin(theta/2)))
    if task=="noise":
        base=np.sqrt([.1,.55,0,.35])*np.exp(1j*np.array([.8,1.7,0,2.4]))
        isxx=abs(data[:,2])>1e-8
        # In the XX branch |10> only comes from sin(delta) * <01|base>.
        delta=np.arcsin(np.clip(abs(data[isxx,2]/base[1]),0,1)).max()
        axes=np.where((rng.random(n)<isxx.mean())[:,None],base[::-1],base*[1,-1,-1,1])
        a=rng.uniform(-delta,delta,(n,1))
        return np.cos(a)*base-1j*np.sin(a)*axes
    bits=np.arange(16)
    spins=1-2*((bits[:,None]>>np.arange(4))%2)
    zz=-np.diag((spins[:,:-1]*spins[:,1:]).sum(1))
    xx=sum(np.eye(16)[bits^(1<<i)] for i in range(4))
    def eig(g):
        return np.linalg.eigh(zz-g[:,None,None]*xx)[1][:,:,0]
    grid=np.linspace(.05,.8,1501)
    bank=eig(grid)
    nearest=grid[(abs(data.conj()@bank.T)**2).argmax(1)]
    return eig(rng.uniform(nearest.min(),nearest.max(),n)).astype(complex)

