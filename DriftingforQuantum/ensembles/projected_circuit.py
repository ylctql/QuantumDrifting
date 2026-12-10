"""Conditional, gate-level pure-state generators for the projected-ensemble test."""
import math
import time

import numpy as np
import torch
from scipy.stats import wasserstein_distance
from torch import nn

from guarded_ar import EPSILON, TEMPERATURES, discrepancy, rms, step_field
from models import CLOCK_STEPS, WIDTH, Diffusion, horizontal, inner
from projected_source import BITS, CZ, D, N, OPS, TEST, TRAIN, VALID, WORDS, features, meter
from scale_study import attraction, moments


ARMS = ("ar","first_noise","guard","moment","label_fit","diffusion")
RATES = {a:(.0005,.002) if a=="diffusion" else (.003,.012) for a in ARMS}
STEPS = (128,384,1024)


def pauli_actions(words):
    ops = OPS[[WORDS.index(w) for w in words]]
    idx = np.abs(ops).argmax(-1)
    signs = np.take_along_axis(ops,idx[:,:,None],axis=-1).squeeze(-1)
    return torch.from_numpy(idx),torch.tensor(signs,dtype=torch.complex64)


class Circuit(nn.Module):
    def __init__(self):
        super().__init__()
        self.angles = nn.Sequential(nn.Linear(6,48),nn.Tanh(),nn.Linear(48,4*N))
        self.register_buffer("noise",torch.tensor(2*BITS-1,dtype=torch.float32))
        self.register_buffer("cz",torch.tensor(CZ,dtype=torch.float32))
        self.register_buffer("bits",torch.tensor(BITS.T.copy(),dtype=torch.bool))
        self.register_buffer("flips",torch.stack([torch.arange(D) ^ (1<<(N-i-1)) for i in range(N)]))

    def local(self,x,layer):
        for site in range(N):
            y,z = layer[:,site,:].unbind(1)
            y,z = y[:,None]/2,z[:,None]/2
            bit = self.bits[site]
            flip = self.flips[site]
            x = (y.cos()*x + (2*bit.float()-1)*y.sin()*x[:,flip])
            x = x*torch.exp(1j*z*(2*bit.float()-1))
        return x

    def parameters_for(self,cond,z):
        cond = torch.as_tensor(cond,dtype=z.dtype).reshape(1,3).expand(len(z),-1)
        return self.angles(torch.cat((cond,z),1)).reshape(-1,2,N,2)

    def forward(self,cond,latent=None):
        z = self.noise if latent is None else latent
        x = torch.zeros((len(z),D),dtype=torch.complex64)
        x[:,0] = 1
        gates = self.parameters_for(cond,z)
        x = self.local(x,gates[:,0])*self.cz
        return self.local(x,gates[:,1])


class ConditionalDiffusion(Diffusion):
    def __init__(self):
        super().__init__(D)
        self.net[0] = nn.Linear(2*D+5+3,WIDTH)

    def score(self,x,t):
        t = torch.as_tensor(t,dtype=torch.float32).expand(len(x),1)
        times = torch.cat([t,(math.pi*t).sin(),(math.pi*t).cos(),
                           (2*math.pi*t).sin(),(2*math.pi*t).cos()],1)
        inputs = torch.cat([torch.view_as_real(x).flatten(1)*math.sqrt(D),times,
                            self.condition.expand(len(x),3)],1)
        raw = torch.view_as_complex(self.net(inputs).reshape(-1,D,2))
        return horizontal(x,raw)/self.clock(t).sqrt().clamp_min(1e-6)

    def forward(self,cond,count=256):
        self.condition = torch.as_tensor(cond,dtype=torch.float32)
        return self.sample(count,CLOCK_STEPS)


def hardware_cost(model,records):
    from qiskit import QuantumCircuit, transpile
    from qiskit.circuit.library import StatePreparation
    from qiskit.quantum_info import Statevector
    from qiskit.transpiler import CouplingMap

    costs = []
    for j,r in enumerate(records[:4]):
        cond = r["cond"]
        start = time.perf_counter()
        qc = QuantumCircuit(N)
        if isinstance(model,ConditionalDiffusion):
            psi = model(cond,1)[0].numpy().astype(np.complex128)
            psi /= np.linalg.norm(psi)
            qc.append(StatePreparation(psi),range(N))
        else:
            latent = model.noise[j:j+1]
            psi = model(cond,latent)[0].numpy()
            gates = model.parameters_for(cond,latent)[0].numpy()
            for l,layer in enumerate(gates):
                for i,(y,z) in enumerate(layer):
                    qc.ry(float(y),N-i-1)
                    qc.rz(float(z),N-i-1)
                if l==0:
                    for i in range(N-1):
                        qc.cz(i,i+1)
        construction = time.perf_counter()-start
        compiled = transpile(qc,basis_gates=["u","cx"],coupling_map=CouplingMap.from_line(N),
                             initial_layout=list(range(N)),optimization_level=1,seed_transpiler=917)
        compiler = time.perf_counter()-start-construction
        if not Statevector.from_instruction(qc).equiv(psi,atol=2e-5):
            raise AssertionError("Circuit gates do not prepare the sampled state")
        costs.append(dict(cx=int(compiled.count_ops().get("cx",0)),depth=compiled.depth(),
                          cx_depth=compiled.depth(lambda inst:len(inst.qubits)==2),
                          build_ms=construction*1000,compile_ms=compiler*1000))
    return {k:float(np.median([r[k] for r in costs])) for k in costs[0]}


def entropies(states):
    # Von Neumann entropy in bits across the first qubit and the other two.
    p = np.linalg.svd(states.reshape(-1,2,D//2),compute_uv=False)**2
    return -(p*np.log2(np.maximum(p,1e-14))).sum(1)


def validation(model,records):
    with torch.no_grad():
        err = [(np.mean(features(model(r["cond"]).numpy(),VALID)**2,0)-r["moments"])**2 for r in records]
    return float(np.sqrt(np.mean(err)))


def evaluate(sample, records):
    out = []
    for i,r in enumerate(records):
        states = sample(r["cond"])
        p = (features(states,TEST)**2).mean(0)
        exact = r["exact"]
        other = records[i^1]["exact"]
        avg = states.T@states.conj()/len(states)
        out.append(dict(instance=i//2,basis=i%2,mse=float(np.mean((p-exact)**2)),
                        shot_mse=float(np.mean((p-r["moments"])**2)),
                        wrong_mse=float(np.mean((p-other)**2)),
                        entropy_w1=float(wasserstein_distance(entropies(states),entropies(r["truth"]))),
                        mean_rho_fro=float(np.linalg.norm(avg-np.eye(D)/D))))
    return out


def nearest(data):
    def sample(cond):
        subset = [r for r in data["train"] if r["cond"][2]==cond[2]]
        return min(subset,key=lambda r:np.linalg.norm(np.array(r["cond"])-cond))["states"]
    return evaluate(sample,data["test"])


def signal(records):
    gap, shot, recognized = [],[],[]
    for i in range(0,len(records),2):
        z,x = records[i:i+2]
        gap.append(float(np.mean((z["exact"]-x["exact"])**2)))
        for a,b in ((z,x),(x,z)):
            err = np.mean((a["moments"]-a["exact"])**2)
            shot.append(float(err))
            recognized.append(bool(err<np.mean((a["moments"]-b["exact"])**2)))
    return dict(gap_rms=float(np.sqrt(np.mean(gap))),record_noise=float(np.sqrt(np.mean(shot))),
                measured_correct=float(np.mean(recognized)))


def train(data,arm,rate,seed,stops,dev,stop_file=None):
    torch.manual_seed(seed+511)
    model = ConditionalDiffusion() if arm=="diffusion" else Circuit()
    opt = torch.optim.Adam(model.parameters(),lr=rate)
    rng = np.random.default_rng([seed,117])
    kick_rng = torch.Generator().manual_seed(seed+112)
    words = meter(TRAIN,False)[0]
    actions = pauli_actions(words)
    grad_data = [(r["cond"],torch.tensor(r["states"],dtype=torch.complex64),
                  torch.tensor(r["mean"],dtype=torch.float32),torch.tensor(r["cross"],dtype=torch.float32))
                 for r in data["train"]]
    keep = {"scale":0,"rescue":0}
    val, curve = {}, {}
    elapsed = 0.
    for t in range(1,max(stops)+1):
        if t%32==1 and stop_file is not None and stop_file.exists():
            raise InterruptedError("Runner stopped; unfinished fit can be resumed")
        started = time.perf_counter()
        cond,ordered,mean,cross = grad_data[rng.integers(len(grad_data))]
        y = ordered[rng.permutation(D)]
        if arm!="diffusion":
            x = model(cond)
        if arm=="diffusion":
            model.condition = torch.tensor(cond,dtype=torch.float32)
            loss = model.loss(y.repeat(4,1))
        elif arm=="moment":
            f = moments(x,actions)
            delta = f.T@f/D-cross
            loss = (f.mean(0)-mean).square().mean()+delta.square().mean()+delta.diag().square().mean()
        elif arm=="label_fit":
            # B's measured bit string is present in the common raw record. Use
            # it as a supervised latent target; at inference sample a fresh label.
            loss = (1-inner(x,ordered).abs().square()).mean()
        elif arm=="guard":
            loss,_,info = step_field(x,y,actions,kick_rng,"guard",exact=True)
            if info["action"] in keep:
                keep[info["action"]] += 1
        else:
            loss = attraction(x,y,actions,TEMPERATURES)
            if arm=="first_noise" and t==1:
                grad, = torch.autograd.grad(loss,x,retain_graph=True)
                with torch.no_grad():
                    floor = EPSILON*discrepancy(x,y,actions,True)[1]
                    direction = horizontal(x,-D*grad)
                    noise = horizontal(x,torch.randn(x.shape,generator=kick_rng,dtype=x.dtype))
                    direction = direction+floor*noise/max(rms(noise),1e-12)
                    direction = direction*floor/max(rms(direction),1e-12)
                loss = -inner(x,direction).real.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
        opt.step()
        elapsed += time.perf_counter()-started
        if t in stops:
            curve[str(t)] = elapsed
            if dev:
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(seed+919)
                    val[str(t)] = validation(model,data["valid"])
    result = dict(validation=val,train_seconds=elapsed,seconds_curve=curve,actions=keep,
                  params=sum(p.numel() for p in model.parameters()))
    if not dev:
        with torch.no_grad():
            torch.manual_seed(seed+11919)
            result["scores"] = evaluate(lambda c:model(c).numpy(),data["test"])
            cond = data["test"][0]["cond"]
            single = lambda: model(cond,1) if arm=="diffusion" else model(cond,model.noise[:1])
            single()
            timings = []
            for _ in range(7):
                start = time.perf_counter()
                for _ in range(4):
                    single()
                timings.append((time.perf_counter()-start)*250.)
            result["cpu_ms_per_sample"] = float(np.median(timings))
            result["hardware"] = hardware_cost(model,data["test"])
    return result
