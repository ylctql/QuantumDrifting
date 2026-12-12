"""Held-out evaluation and teacher-level summaries. Never imported by the device."""
from functools import lru_cache
from itertools import product
import math

import curve_jobs
import numpy as np
from scipy.optimize import brentq
from scipy.stats import t

from curve_score import Panels, WEIGHTS, FAMILIES
from shared_circuits import CELLS, X, Y, Z, spins
from fair_training import moments


def transfer(u):
    """Same-site Pauli transfer blocks of a known process, for isolated scoring only."""
    count, d, _ = u.shape
    n = d.bit_length()-1
    ops = np.stack([np.kron(a, b.T).T.ravel() for a, b in product((X, Y, Z), repeat=2)])
    out = []
    for site in range(n):
        x = u.reshape((count,)+(2,)*(2*n))
        x = np.moveaxis(x, [1+site, 1+n+site], [1, 2]).reshape(count, 4, -1)
        gram = (x @ x.conj().transpose(0, 2, 1)).reshape(count, 16)
        out.append((gram @ ops.T).real/d)
    return np.column_stack(out)


def fit_physics(cell, mean):
    r = np.asarray(mean).reshape(-1, 3, 3).mean(axis=0)
    if cell == 4:
        v = (r[0, 0]+r[1, 1]+1j*(r[1, 0]-r[0, 1]))/2
        a, b, obs = .6, 1., abs(v)
        param = np.clip(np.angle(v), -.3, .3)
    elif cell == 7:
        a, b, obs = np.pi/3, 2*np.pi/3, r[1, 1]
        denom = 1-np.clip(obs, np.sinc(b/np.pi), np.sinc(a/np.pi))
        param = np.clip((1-r[2, 2])/denom, .2, .8)
    else:
        raise ValueError("Unknown physical model")
    y = np.clip(obs, np.sinc(b/np.pi), np.sinc(a/np.pi))
    angle = brentq(lambda s: np.sinc(s/np.pi)-y, a, b)
    return float(param), float(angle if cell == 4 else angle/2)


def physical_draw(cell, params, z):
    p, w = params
    a = w*(2*z[:, 0]-1)
    if cell == 4:
        return np.eye(2)[None]*np.exp(-.5j*(a+p)[:, None]*spins(1).T)[:, None, :]
    axis = np.stack((np.kron(X, X), np.kron(Z, Z)))[(z[:, 1] >= p).astype(int)]
    return np.cos(a)[:, None, None]*np.eye(4) - 1j*np.sin(a)[:, None, None]*axis


class Grader(Panels):
    @lru_cache(None)
    def cross_data(self, base, cell, instance, panel, size):
        """Factor exact sparsity, transposition symmetry and discrete atoms only."""
        from shared_circuits import rng_for
        from shared_scoring import teacher_for
        a, within, _ = self.target(base,cell,instance,panel,size)
        t = teacher_for(base,cell,instance)
        if t.bank is not None:
            # Same draw order as Teacher.draw; coalesce only identical teacher rows.
            rng = rng_for(base,cell,instance,8,self.tag,panel)
            ids = rng.choice(len(t.bank),size=size,p=t.mass)
            mass = np.bincount(ids,minlength=len(t.bank))/size
            return self.upload(t.bank), within, self.upload(mass), None
        if t.family == "exchange":
            # Real symmetric Hamiltonian: exp(-itH) is complex symmetric.
            # Group (u,v) and (v,u) without double counting the diagonal.
            keep = np.zeros((t.d,t.d),bool)
            for ix,_ in t.blocks:
                keep[np.ix_(ix,ix)] = True
            i,j = np.where(np.triu(keep))
            lo,hi = self.upload(j*t.d+i), self.upload(i*t.d+j)
            mask = self.upload(i!=j)
            return a.flatten(1)[:,hi], within, None, (lo,hi,mask)
        return a, within, None, None

    def score(self,job,weights,spread):
        if not self.torch or job.panel < 256:
            return super().score(job, weights, spread)
        from fair_cuda import within
        torch = self.torch
        ids = job.base,job.cell,job.instance
        n = CELLS[job.cell][1]
        w = self.upload(np.asarray(weights))
        scores = []
        for panel in (0,1):
            a, stored, mass, sectors = self.cross_data(*ids,panel,job.panel)
            design = self.design(*ids,job.replica,job.k,panel,job.panel)
            b = self.student(design,w,n)
            if sectors is not None:
                lo,hi,mask = sectors
                by_row = b.flatten(1)
                other = by_row[:,hi]+by_row[:,lo]*mask
                f = (a.conj() @ other.T).abs().div_(1<<n).square_()
                cross = f.neg_().add_(1).clamp_(0,1).sqrt_().mean()
            elif mass is not None:
                cross = mass @ self.distance(a,b).mean(1)
            else:
                cross = self.distance(a,b).mean()
            own = within(torch,design @ w,n) if n >= 4 else self.within(b)
            scores.append((2*cross-stored-own)/spread)
        return torch.stack(scores).tolist()

    def host(self, x):
        return x.cpu().numpy() if self.torch else x

    @lru_cache(None)
    def reference_moments(self, *args):
        r = transfer(self.host(self.target(*args)[0]))
        return moments(r, r)

    def extras(self, job, point, spread):
        # A prediction benchmark for the very same sufficient statistics.
        from shared_circuits import rng_for
        ids = job.base, job.cell, job.instance
        w = self.upload(np.asarray(point["weights"]))
        n = CELLS[job.cell][1]
        direct, generated, physical = [], [], []
        estimates = point["moments"]
        for panel in (0, 1):
            args = *ids, panel, job.panel
            truth = self.reference_moments(*args)
            design = self.design(*ids, job.replica, job.k, panel, job.panel)
            r = transfer(self.host(self.student(design, w, n)))
            for value, output in [(estimates, direct), (moments(r, r), generated)]:
                output.append([float(np.sqrt(np.mean((x-y)**2))) for x, y in zip(value, truth)])
            if job.cell in (4, 7):
                theta = fit_physics(job.cell, estimates[0])
                z = rng_for(*ids, job.replica, 9, self.tag, panel).random((job.panel, 3))
                b = self.upload(physical_draw(job.cell, theta, z))
                a, within, _ = self.target(*args)
                physical.append(float((2*self.distance(a, b).mean()-within-self.within(b))/spread))
        result = dict(direct_rmse=direct, generator_rmse=generated, teacher=point["paid"]["teacher"])
        if physical:
            result.update(physical=physical, params=theta, deployment_cx=0 if job.cell == 4 else 2)
        return result


def select(spec, jobs, rows):
    choice, risk = {}, {}
    for rule in spec["methods"]:
        cells = []
        for cell in range(len(CELLS)):
            selected = []
            for k in spec["capacities"]:
                subset = [j for j in jobs if (j.rule,j.cell,j.k) == (rule,cell,k)]
                vals = []
                for c in range(len(spec["grid"])):
                    scores = [rows[j.key]["points"][-1]["scores"] for j in subset if j.candidate == c]
                    if len(scores) != spec["tune_teachers"]:
                        raise ValueError("Incomplete schedule grid")
                    vals.append(float(np.mean(scores)))
                idx = int(np.argmin(vals))
                choice[f"{rule}-{cell}-{k}"] = dict(candidate=idx, tuning_scores=vals)
                selected.append(vals[idx])
            cells.append(np.mean(selected))
        risk[rule] = float(WEIGHTS @ cells)
    return dict(choice=choice, risks=risk, challenger=min(spec["methods"][1:], key=risk.get))


def cube(spec, jobs, rows, value):
    x = np.full((len(CELLS), spec["teachers"], spec["replicas"], len(spec["capacities"])), np.nan)
    for j in jobs:
        x[j.cell, j.instance, j.replica, spec["capacities"].index(j.k)] = value(rows[j.key])
    if not np.isfinite(x).all():
        raise ValueError("Missing or nonfinite pairs")
    return x


def paired(a, b, weights):
    d = (a-b).mean(axis=(2, 3))
    m = d.shape[1]
    delta = float(weights @ d.mean(axis=1))
    radius = float(t.ppf(.975, m-1)*math.sqrt((weights**2) @ d.var(axis=1, ddof=1)/m))
    return dict(delta=delta, lower=delta-radius, upper=delta+radius)


def comparisons(spec, section, cap, arrays, reference):
    groups = [("suite", WEIGHTS, slice(None))]
    for f in dict.fromkeys(FAMILIES):
        groups.append((f, np.array([float(g == f) for g in FAMILIES])/FAMILIES.count(f), slice(None)))
    groups.extend((f"{f}-{n}q", w, slice(None)) for (f, n), w in zip(CELLS, np.eye(len(CELLS))))
    groups.extend((f"K{k}", WEIGHTS, slice(i,i+1)) for i, k in enumerate(spec["capacities"]))
    result = []
    for group, w, ks in groups:
        for method, a in arrays.items():
            x, y = arrays[reference][:,:,:,ks], a[:,:,:,ks]
            result.append(dict(section=section, cap=cap, group=group, method=method,
                               score=float(w @ y.mean(axis=(1,2,3))), reference=reference,
                               **paired(x, y, w)))
    return result


def verdict(spec, table, challenger):
    data = {r["group"]:r for r in table if r["section"] == "total"
            and r["cap"] == spec["primary"] and r["method"] == challenger}
    main = data["suite"]
    wins = sum(data[f]["delta"] < 0 for f in set(FAMILIES))
    losses = sum(data[f]["delta"] > 0 for f in set(FAMILIES))
    result = "unresolved"
    if main["upper"] < -spec["margin"] and wins >= spec["families"]:
        result = "qdm"
    if main["lower"] > spec["margin"] and losses >= spec["families"]:
        result = challenger
    lower = [r["method"] for r in table if r["section"] == "total" and r["cap"] == spec["primary"]
             and r["group"] == "suite" and r["delta"] > 0]
    return dict(primary=main, decision=result, families_better=wins, families_worse=losses, lower_than_qdm=lower)
