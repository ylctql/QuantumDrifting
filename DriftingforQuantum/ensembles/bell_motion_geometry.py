"""Target-blind BELL-004 branch updates and two-way Fubini–Study matching."""
import copy
import time
from pathlib import Path

from bell_motion_anchors import ORIGINS, PROJECT, TIMES, digest, state_hash
from bell_one_step import (D, HIGH, INITS, LOW, METHODS, ROOT, SPLIT, config, generator, marginal_law,
                           np, probabilities, read, sample_counts, shifted_probes, slope, torch)
from bell_exact_update import fields
from projected_source import target

ANCHORS = ROOT/"results"/"bell-motion-anchors-84eba114e191"
GRID = np.arange(17)/8
MIN_RADIUS = 1e-4


def tolerance(radius):
    return np.maximum(1e-6, .005*radius)


def public_conditions(seed):
    # The public RNG in copy_cost_source.controls; generate no held-out ground truth.
    xy = np.random.default_rng([seed,32]).uniform(-1,1,(SPLIT//2+4,2))
    return np.column_stack((np.repeat(xy,2,axis=0),np.tile([-1.,1.],len(xy))))


def training_basis(seed, index, conditions):
    if not 0<=index<SPLIT:
        raise ValueError("A held-out condition was sent to the training source")
    private = np.random.default_rng([seed,31])
    scale,offset = private.uniform(.72,1.16,2),private.uniform(-.3,.3,2)
    return target(np.tanh(conditions[index,:2]*scale+offset),int(conditions[index,2]>0))


def load_state(seed,init,origin,step):
    stem = f"{seed}-{init}-{origin}"
    file = ANCHORS/(stem+".pt")
    if digest(file)!=read(ANCHORS/(stem+".json"))["bundle_sha256"]:
        raise ValueError(f"Anchor integrity failure: {stem}")
    record = torch.load(file,map_location="cpu",weights_only=True)
    if (record["seed"],record["init"],record["origin"])!=(seed,init,origin):
        raise ValueError("Incorrect anchor")
    return record["states"][step]


def params(model):
    return torch.nn.utils.parameters_to_vector(model.parameters()).detach().clone()


class Branch:
    def __init__(self,seed,init,step,state):
        self.model = generator(seed,init)
        self.state = state
        self.opt = torch.optim.Adam(self.model.parameters(),lr=.012)
        self.restore()
        if state_hash(self.model,self.opt,step)!=state["state_sha256"]:
            raise ValueError("Weights or Adam moments changed on load")
        self.w = params(self.model).double()

    def restore(self):
        self.model.load_state_dict(self.state["model"])
        self.opt.load_state_dict(copy.deepcopy(self.state["adam"]))
        self.opt.zero_grad(set_to_none=True)

    def move(self,condition,gates,slopes):
        self.restore()
        angles = self.model.parameters_for(condition,self.model.noise)
        loss = -(angles.reshape(D,12)[np.arange(D),gates]*torch.as_tensor(12*slopes,dtype=angles.dtype)).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(),5.,error_if_nonfinite=True)
        self.opt.step()
        return params(self.model).double()-self.w


def make_moves(branch,seed,init,origin,t,packet,mode,reps):
    c,gates = branch.state["next_packets"][packet]
    gates = np.asarray(gates)
    cond = public_conditions(seed)
    support = training_basis(seed,c,cond)
    branch.restore()
    model = branch.model
    probes = shifted_probes(model,model.parameters_for(cond[c],model.noise),gates)
    cfg = config("A","L1",False)
    exact = fields(probes,support,cfg)
    rng = np.random.default_rng([seed,47004,mode,INITS.index(init),ORIGINS.index(origin),t,packet])
    draws = []
    for side in (support,probes[0]):
        law,_ = marginal_law(probabilities(probes,side),cfg["lambda"])
        low = sample_counts(rng,law,reps,LOW)
        draws.append((low,low+sample_counts(rng,law,reps,HIGH-LOW)))
    moves = {}
    for m in METHODS:
        e = branch.move(cond[c],gates,exact[m+"_exact"])
        finite = {}
        for j,b in enumerate((LOW,HIGH)):
            grad = slope(draws[0][j],b,m,cfg["lambda"])-slope(draws[1][j],b,m,cfg["lambda"])
            finite[b] = torch.stack([branch.move(cond[c],gates,x) for x in grad])
        # Repeat after all other branches; a stale moment or step counter must fail this check.
        if not torch.equal(branch.move(cond[c],gates,exact[m+"_exact"]),e):
            raise ValueError("Branch order affected native Adam displacement")
        moves[m] = (e,finite)
    branch.restore()
    return moves


class Geometry:
    """Batched evaluation of the archived circuit on the 64 fixed public input/latent pairs."""
    def __init__(self,branch,held):
        self.model,self.w = branch.model,branch.w
        self.shapes = [p.shape for p in self.model.angles.parameters()]
        self.sizes = [s.numel() for s in self.shapes]
        self.inputs = torch.cat([torch.as_tensor(held,dtype=torch.float32).repeat_interleave(D,0),
                                 self.model.noise.repeat(len(held),1)],dim=1)
        self.base = self.states(self.w[None])[0]
        with torch.no_grad():
            original = torch.stack([self.model(c) for c in held]).reshape(-1,D).to(torch.complex128)
        original = original/original.norm(dim=-1,keepdim=True)
        torch.testing.assert_close(self.base,original,rtol=2e-6,atol=2e-6)
        if self.distances(torch.zeros_like(self.w)[None],np.array([1.]))[0]>1e-7:
            raise ValueError("Zero displacement changed a state")

    @torch.no_grad()
    def states(self,weights):
        n = len(weights)
        w1,b1,w2,b2 = [x.reshape(n,*s) for x,s in zip(weights.float().split(self.sizes,dim=1),self.shapes)]
        h = torch.tanh(self.inputs@w1.transpose(1,2)+b1[:,None])
        angles = (h@w2.transpose(1,2)+b2[:,None]).reshape(-1,2,3,2)
        x = torch.zeros((len(angles),D),dtype=torch.complex64)
        x[:,0] = 1
        x = self.model.local(x,angles[:,0])*self.model.cz
        x = self.model.local(x,angles[:,1]).reshape(n,-1,D).to(torch.complex128)
        return x/x.norm(dim=-1,keepdim=True)

    def angles(self,u,alpha):
        x = self.states(self.w+torch.as_tensor(alpha,dtype=torch.float64)[:,None]*u)
        overlap = (self.base.conj()*x).sum(-1).abs().clamp(0.,1.)
        return torch.acos(overlap).numpy()

    def distances(self,u,alpha):
        return np.sqrt((self.angles(u,alpha)**2).mean(axis=1))


def scan(geom,u):
    return np.column_stack([geom.distances(u,np.full(len(u),a)) for a in GRID])


def roots(geom,u,grid,wanted):
    """Solve one branch per row. Report unreachable radii rather than returning a clipped endpoint."""
    n = len(wanted)
    alpha = np.full(n,np.nan)
    reason = np.full(n,"ok",dtype=object)
    left,right = np.zeros(n),np.zeros(n)
    bound = np.zeros(n)
    eps = tolerance(wanted)
    for i,curve in enumerate(grid):
        peak = np.maximum.accumulate(curve)
        folds = np.flatnonzero(peak-curve>tolerance(peak))
        end = int(folds[0]-1) if len(folds) else len(curve)-1
        bound[i] = np.max(curve[:end+1])
        if min(wanted[i],curve[8])<MIN_RADIUS:
            reason[i] = "small_radius"
        elif end<8:
            reason[i] = "fold_before_native"
        elif wanted[i]>bound[i]+eps[i]:
            reason[i] = "fold_limit" if len(folds) else "alpha_cap"
        else:
            # First crossing; endpoints just inside tolerance also count.
            k = int(np.flatnonzero(curve[:end+1]>=wanted[i]-eps[i])[0])
            if abs(curve[k]-wanted[i])<=eps[i]:
                alpha[i] = GRID[k]
            else:
                left[i],right[i] = GRID[k-1],GRID[k]
    for _ in range(24):
        ids = np.flatnonzero((reason=="ok")&np.isnan(alpha))
        if not len(ids):
            break
        mid = (left[ids]+right[ids])/2
        value = geom.distances(u[ids],mid)
        good = np.abs(value-wanted[ids])<=eps[ids]
        alpha[ids[good]] = mid[good]
        lo = value<wanted[ids]
        left[ids[lo]],right[ids[~lo]] = mid[lo],mid[~lo]
    reason[(reason=="ok")&np.isnan(alpha)] = "bisection_limit"
    ids = np.flatnonzero(reason=="ok")
    err = np.full(n,np.nan)
    if len(ids):
        err[ids] = abs(geom.distances(u[ids],alpha[ids])-wanted[ids])
        reason[ids[err[ids]>eps[ids]]] = "verification"
    return [dict(status=str(reason[i]),alpha=float(alpha[i]) if reason[i]=="ok" else None,
                 error_rad=float(err[i]) if np.isfinite(err[i]) else None,
                 reachable_max_rad=float(bound[i])) for i in range(n)]


def match_packet(branch,geom,seed,init,origin,t,packet,mode,reps):
    start = time.perf_counter()
    moves = make_moves(branch,seed,init,origin,t,packet,mode,reps)
    update_s = time.perf_counter()-start
    rows = []
    scan_s = root_s = 0.
    for m,(e,finite) in moves.items():
        mark = time.perf_counter()
        eg = scan(geom,e[None])
        re = float(eg[0,8])
        self_root = roots(geom,e[None],eg,np.array([re]))[0]
        if re>=MIN_RADIUS and self_root["status"]=="ok":
            check = geom.distances(e[None],np.array([self_root["alpha"]]))[0]
            if abs(check-re)>tolerance(re):
                raise ValueError("Identical ray mismatch")
        scan_s += time.perf_counter()-mark
        for b,u in finite.items():
            mark = time.perf_counter()
            fg = scan(geom,u)
            rf = fg[:,8]
            scan_s += time.perf_counter()-mark
            mark = time.perf_counter()
            e_at_f = roots(geom,e.expand(reps,-1),np.repeat(eg,reps,axis=0),rf)
            f_at_e = roots(geom,u,fg,np.full(reps,re))
            root_s += time.perf_counter()-mark
            for i in range(reps):
                rows.append(dict(method=m,budget=b,rep=i,r_e=re,r_f=float(rf[i]),
                                 e_at_f=e_at_f[i],f_at_e=f_at_e[i]))
    return rows,dict(scan_s=scan_s,root_s=root_s,update_s=update_s,packet_s=time.perf_counter()-start)
