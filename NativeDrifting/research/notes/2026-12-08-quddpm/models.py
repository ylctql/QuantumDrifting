"""Matched generators and the expectation-channel implementation of native drifting."""
import math
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

def configurations(arm):
    if arm == "ot":
        return [(0,lr,0.) for lr in (.012,.035)]
    return [(bw,lr,t) for bw in ("2","8","anneal") for lr in (.012,.035)
            for t in ((.06,.20) if arm=="register" else (0.,))]

class Generator(torch.nn.Module):
    """Exponentiate |w(z)><0| - |0><w(z)| in a fixed, data-independent basis."""
    def __init__(self,d,seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        c = lambda *shape: torch.randn(*shape,generator=g)
        unitary,_ = torch.linalg.qr(torch.complex(c(d,d),c(d,d)))
        self.register_buffer("basis",unitary.T.contiguous())
        self.register_buffer("projection",c(6,12)/math.sqrt(6))
        self.register_buffer("offset",c(12))
        self.weights = torch.nn.Parameter(c(19,2*(d-1))*.25/math.sqrt(d))
    def forward(self,z):
        features = torch.cat((torch.ones_like(z[:,:1]),z,torch.tanh(z@self.projection+self.offset)),1)
        w = torch.complex(*(features@self.weights).chunk(2,dim=1))
        r = torch.linalg.vector_norm(w,dim=1,keepdim=True)
        amplitudes = torch.cat((torch.cos(r),torch.sinc(r/math.pi)*w),1)
        return amplitudes @ self.basis

def overlaps(x,y):
    return (x.conj() @ y.T).abs().square()

def outer(x):
    return x.unsqueeze(-1)*x.conj().unsqueeze(-2)

def kernel_max(train):
    f = overlaps(train[:128],train[:128])
    upper = torch.triu_indices(len(f),len(f),1)
    width = (1-f[upper[0],upper[1]]).median().item()
    return min(64.,max(2.,3/max(width,1e-6)))

def register_teacher(x,y,q,positive,negative,t):
    d = x.shape[1]
    X = outer(x)
    state = X
    ident = torch.eye(d,dtype=x.dtype)
    for anchors,logits,sign in ((y,positive,1),(q,negative,-1)):
        weighted = logits.softmax(1).to(x.dtype) @ outer(anchors).reshape(len(anchors),-1)
        avg = weighted.reshape(-1,d,d)
        for phase in (-1,1):
            R = ident+(1j*phase-1)*X
            sigma = R @ avg @ R.mH
            a = -phase*sign*t
            c,s = math.cos(a),math.sin(a)
            state = c*c*state+s*s*sigma-1j*c*s*(sigma@state-state@sigma)
    return state

def train_checkpoints(arm,config,states,seed,at=(60,120,240)):
    bw,rate,t = config
    data = torch.tensor(states,dtype=torch.complex64)
    n,d = data.shape
    model = Generator(d,seed)
    max_beta = kernel_max(data) if bw=="anneal" else float(bw)
    rng = torch.Generator().manual_seed(seed+2131)
    opt = torch.optim.Adam(model.parameters(),lr=rate)
    batch = 40
    bill = 0.
    for step in range(1,max(at)+1):
        z = torch.randn(batch,6,generator=rng)
        zref = torch.randn(batch,6,generator=rng)
        y = data[torch.randperm(n,generator=rng)[:batch]]
        x = model(z)
        with torch.no_grad():
            q = model(zref)
        if arm=="ot":
            f = overlaps(x,y)
            _,j = linear_sum_assignment(-f.detach().numpy())
            loss = -f[torch.arange(batch),j].mean()
        else:
            beta = 2*(max_beta/2)**min(1.,(step-1)/100) if bw=="anneal" else max_beta
            lp = beta*(overlaps(x,y)-1)
            lq = beta*(overlaps(x,q)-1)
            if arm=="drift":
                loss = (lq.logsumexp(1)-lp.logsumexp(1)).mean()
            elif arm=="mmd":
                loss = (lq.exp()-lp.exp()).mean()
            elif arm=="register":
                with torch.no_grad():
                    teacher = register_teacher(x.detach(),y,q,lp.detach(),lq.detach(),t)
                    hp = lp.detach().double().exp().mean(1)
                    bill += (2*(1+beta/hp)).mean().item()
                loss = -((x.conj().unsqueeze(1) @ teacher @ x.unsqueeze(2)).real.mean())
            else:
                raise ValueError(arm)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in at:
            yield step,model,{"beta":None if arm=="ot" else beta,
                              "expected_target_copies_per_teacher_so_far":bill/step if arm=="register" else None}

def generate(model,rng,n):
    with torch.no_grad():
        return model(torch.tensor(rng.normal(size=(n,6)),dtype=torch.float32)).numpy().astype(complex)

