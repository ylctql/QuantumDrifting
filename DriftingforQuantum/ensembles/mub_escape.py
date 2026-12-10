"""Full-space paired escape experiment and its scalar diagnostic."""
from collections import Counter
from dataclasses import dataclass
import math
import time

import numpy as np
import torch

from graph_pairing import ANGLE_STEP, kick, raw_field
from guarded_ar import TEMPERATURES, rms
from models import exp_map, horizontal, overlap, product
from scale_study import moments, pauli_actions
from trajectory_graph_data import graph_basis


D, R, HORIZON = 32, .025, 200
DIVISORS = (4, 8, 16, 32, 64, 128)
BIASES = (.005, .02, .08)
COPIES = tuple(63*m for m in (256, 1024, 4096, 16384))
TOL = 32*torch.finfo(torch.float64).eps


@dataclass(frozen=True)
class Case:
    kind: str
    value: float = 0

    @property
    def name(self):
        return f"{self.kind}-{self.value}"


CASES = (Case("zero"), *(Case("axis", d) for d in DIVISORS),
         *(Case("mixed", d) for d in (4, 16, 128)),
         *(Case(k,b) for b in BIASES for k in ("parity","bit","shuffled")),
         *(Case(k,m) for m in COPIES for k in ("fixed","fresh")))


class Geometry:
    def __init__(self):
        self.eye = torch.eye(D, dtype=torch.complex128)
        self.target = torch.as_tensor(graph_basis())
        self.actions = pauli_actions(5)
        signs = torch.tensor([(-1)**i.bit_count() for i in range(D)], dtype=torch.float64)
        self.parity = signs
        # O = D_CZ X^5 D_CZ*, acting on each computational basis row.
        self.stable = ((self.target.T*signs) @ self.target.conj()).T.contiguous()
        self.unstable = self.stable * (1-2*(torch.arange(D)%2))[:,None]
        self.pair_mask = (self.eye.abs()+self.eye.flip([1]).abs()).bool()

    def curve(self, theta):
        return math.cos(theta)*self.eye + math.sin(theta)*self.unstable

    def tangent(self, theta):
        return -math.sin(theta)*self.eye + math.cos(theta)*self.unstable

    def theory(self, p):
        # Eqs. (2), (3), (7), independent of trajectory fits or finite differences.
        anchors = torch.cat([self.target,self.eye])
        obs = moments(anchors,self.actions)
        gram = overlap(anchors,anchors)+.15*product(obs,obs)
        diag = gram.diagonal()
        dist = (diag[D:,None]+diag[None,:]-2*gram[D:]).clamp_min(0).sqrt()
        idx = torch.arange(D)
        dist[idx,D+idx] = 0.
        scale = float(dist.mean())
        terms, weight_coeff = [], []
        h = float((p-1/D).norm())
        for temp in TEMPERATURES:
            logits = -dist/(temp*scale)
            logits[idx,D+idx] = -torch.inf
            a = (logits.softmax(0)*logits.softmax(1)).sqrt()
            pos, neg = a[:,:D], a[:,D:]
            pm, nm = pos.sum(1,keepdim=True), neg.sum(1,keepdim=True)
            coeff = torch.cat([pos*nm,-neg*pm],dim=1)
            norm2 = (coeff@gram*coeff).sum(1).mean()
            norm = norm2.clamp_min(1e-16).sqrt()
            terms.append(float((2*pm*nm).mean()/norm)/(len(TEMPERATURES)*scale*temp))
            mass = float((pm*nm).mean())
            weight_coeff.append(2*mass/(len(TEMPERATURES)*scale*math.sqrt(max(float(norm2)+(mass*h)**2,1e-16))))
        lam = 2*sum(terms)/(D**2*float(dist[0,0])*scale)
        return 1+ANGLE_STEP*lam, sum(weight_coeff)*h/math.sqrt(D)


def component(field, tangent):
    return float((field*tangent.conj()).sum(1).real.mean())


class ShotRecords:
    """Independent single-copy measurement of the first density-matrix column."""
    def __init__(self, target, copies, seed):
        if copies % (2*D-1):
            raise ValueError("Budget must split equally over the 63 settings")
        self.n = copies//(2*D-1)
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, 304]))
        psi = target.numpy()
        self.p0 = np.abs(psi[:,0])**2
        self.sub = self.p0[:,None] + np.abs(psi[:,1:])**2
        first_column = psi[:,1:]*psi[:,0,None].conj()
        self.plus = np.clip(.5+np.stack([first_column.real, first_column.imag])/self.sub,0,1)

    def draw(self):
        # X_0j and Y_0j have outcomes +1, -1, 0. Count aggregation has the exact
        # multinomial law and uses constant memory even at large per-state budgets.
        n0 = self.rng.binomial(self.n, self.p0)
        occupied = self.rng.binomial(self.n, self.sub, size=self.plus.shape)
        plus = self.rng.binomial(occupied,self.plus)
        real, imag = (2*plus-occupied)/2
        column = np.column_stack([n0,real+1j*imag])
        norm = np.linalg.norm(column,axis=1)
        column[norm==0,0] = 1
        return torch.from_numpy(column/np.where(norm==0,1,norm)[:,None])


def initial(case, seed, geo):
    p = torch.full((D,),1/D,dtype=torch.float64)
    x = geo.eye
    if case.kind in ("axis","mixed"):
        v = geo.unstable
        if case.kind == "mixed":
            rng = torch.Generator().manual_seed(seed+17000)
            noise = horizontal(x,torch.randn(x.shape,dtype=x.dtype,generator=rng))
            # Remove the unstable direction rowwise before adding a 10% transverse component.
            noise -= (noise*v.conj()).sum(1,keepdim=True).real*v
            noise /= noise.norm(dim=1,keepdim=True)
            v = (v+.1*noise)/math.sqrt(1.01)
        x = exp_map(x, (R/case.value)*v)
    elif case.kind in ("parity","bit","shuffled"):
        if case.kind == "parity":
            signs = geo.parity
        elif case.kind == "bit":
            signs = 1-2*(torch.arange(D)%2)
        else:
            permutation = torch.randperm(D,generator=torch.Generator().manual_seed(seed+18000))
            signs = geo.parity[permutation]
        p = (1+case.value*signs.to(torch.float64))/D
    return x,p


def observe(x, geo):
    diag = x.diagonal()
    off = x.clone()
    off.diagonal().zero_()
    angles = torch.atan2(off.norm(dim=1),diag.abs())
    radius = float(angles.square().mean().sqrt())
    best, label = overlap(x,geo.target).max(dim=1)
    modes = int(label[best >= .8].unique().numel())
    leakage = float(torch.linalg.vector_norm(x.masked_fill(geo.pair_mask,0))/math.sqrt(D))
    return radius,modes,leakage


def pair(case, seed, steps):
    started = time.perf_counter()
    geo = Geometry()
    x0,p = initial(case,seed,geo)
    states = {a:x0 for a in ("ar","guard")}
    hit = {a:dict(exit=None,first=None,all=None) for a in states}
    counts = Counter()
    rescue_rng = torch.Generator().manual_seed(seed+19000)
    weighted = case.kind in ("parity","bit","shuffled")
    observed = case.kind in ("fresh","fixed")
    shot = ShotRecords(geo.target,int(case.value),seed) if observed else None
    y = shot.draw() if observed else geo.target
    sample_sets = int(observed)
    first, last, max_leak, first_leak = {}, {}, dict.fromkeys(states,0.), dict.fromkeys(states)
    first_rescue = None
    target_fidelity = float(overlap(y,geo.target).diagonal().mean())
    # An auxiliary, original-AR, one-dimensional instrument tests the RMS law
    # without assuming that the fastest full-space eigenvector is the analytic mode.
    theta = 0.
    scalar = [theta] if observed else []
    for k in range(steps+1):
        for arm,x in states.items():
            radius,modes,leak = observe(x,geo)
            max_leak[arm] = max(max_leak[arm],leak)
            if leak > 1e-8 and first_leak[arm] is None:
                first_leak[arm] = k
            for label,reached in (("exit",radius>=R),("first",modes>=1),("all",modes==D)):
                if reached and hit[arm][label] is None:
                    hit[arm][label] = k
            if k==steps:
                last[arm] = dict(radius=radius,modes=modes)
        if k==steps:
            break
        if k and case.kind=="fresh":
            y = shot.draw()
            sample_sets += 1
        for arm,x in list(states.items()):
            guarded = arm=="guard"
            raw,floor = raw_field(x.detach().requires_grad_(),y,p,geo.actions,not weighted,guarded or k==0)
            a = rms(raw)
            if k==0:
                first[arm] = dict(raw_rms=a,floor=floor,z_force=component(raw,geo.unstable))
            field = raw
            if guarded:
                if a >= floor:
                    counts["keep"] += 1
                elif a > TOL:
                    field = raw*(floor/a)
                    counts["scale"] += 1
                else:
                    direction,_ = kick(x,y,p,"balanced",rescue_rng)
                    field = floor*direction
                    counts["rescue"] += 1
                    if first_rescue is None:
                        first_rescue = k+1
            states[arm] = exp_map(x.detach(),ANGLE_STEP*field)
        if observed:
            if k==0:
                z_force = first["ar"]["z_force"]
            else:
                q = geo.curve(theta)
                raw,_ = raw_field(q.requires_grad_(),y,p,geo.actions,True,False)
                z_force = component(raw,geo.tangent(theta))
            theta += ANGLE_STEP*z_force
            scalar.append(theta)
    # Disjoint records estimate the field-noise variance entering Eq. (13).
    probes = []
    if case.kind=="fresh":
        check = ShotRecords(geo.target,int(case.value),seed+100000)
        for _ in range(4):
            f,_ = raw_field(geo.eye.detach().requires_grad_(),check.draw(),p,geo.actions,True,False)
            probes.append(component(f,geo.unstable))
    gain,weight_speed = geo.theory(p)
    return dict(case=case.name,kind=case.kind,value=case.value,seed=seed,steps=steps,
                gain=gain,predicted_weight_speed=weight_speed,events=hit,initial_field=first,
                guard_counts=dict(counts),first_rescue=first_rescue,last=last,probe_forces=probes,
                first_target_fidelity=target_fidelity,probe_copies=int(D*case.value*len(probes)),
                max_offpair=max_leak,first_offpair=first_leak,scalar_angles=scalar,
                target_copies=int(sample_sets*D*case.value) if observed else 0,seconds=time.perf_counter()-started)
