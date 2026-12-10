"""BELL-002 paid predictions. No arm scores or oracle choices enter this executable."""
import hashlib
from pathlib import Path

from bell_one_step import (CHUNK, D, HIGH, INITS, LOW, METHODS, ROOT, SEEDS, SPLIT,
                           FirstStep, Progress, config, controls, features, generator,
                           np, probabilities, result_folder, save, schedule, shifted_probes,
                           slope, torch)
from copy_cost_source import BudgetEnd
from filelock import FileLock
from scipy.stats import binom

PILOTS, PAIRS, CANDIDATES, OUTER, INNER = 24, 512, 128, 64, 32
CAP = int(.1 * (HIGH-LOW)*D*(1+np.exp(-1)))
CAPS = dict(target=CAP, model=CAP, inverse=2*CAP)
MARGIN = 1e-4
PROTOCOL = ROOT.parent / "research" / "notes" / "BELL-002-probe-protocol.md"


def folder_path():
    h = hashlib.sha256()
    for path in (Path(__file__),PROTOCOL):
        h.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return result_folder() / ("probe-"+h.hexdigest()[:12])


class ShotDevice:
    """Born probabilities are private to the simulator. Only raw observations and bills exit."""
    def __init__(self, target, probes, rng):
        self.rng = rng
        self.target_ex = features(target, ("ZXZ",))[:,0]
        self.sides = {key:probabilities(probes,support) for key,support in
                      (("target",target),("model",probes[0]))}
        self.bill = dict.fromkeys(CAPS,0)

    def charge(self, amount, *keys):
        used = min(int(amount), *(CAPS[key]-self.bill[key] for key in keys))
        for key in keys:
            self.bill[key] += used
        if used < amount:
            raise BudgetEnd("paid probe")

    def paired_pauli(self):
        self.charge(2*PAIRS,"target")
        labels = self.rng.integers(D,size=PAIRS)
        p = np.clip((1+self.target_ex[labels])/2,0.,1.)
        equal = (self.rng.random(PAIRS)<p) == (self.rng.random(PAIRS)<p)
        return int(equal.sum())

    def side(self, key):
        base,plus,minus = self.sides[key]
        latent = np.repeat(np.arange(D),CANDIDATES)
        labels = self.rng.integers(D,size=len(latent))
        lengths = self.rng.poisson(1.,size=len(latent))
        alive = np.ones(len(latent),dtype=bool)
        for k in range(lengths.max(initial=0)):
            at = np.flatnonzero(alive & (lengths>k))
            self.charge(len(at),key,"inverse")
            alive[at] = self.rng.random(len(at)) < base[latent[at],labels[at]]
        at = np.flatnonzero(alive)
        self.charge(2*len(at),key,"inverse")
        plus_bit = self.rng.random(len(at)) < plus[latent[at],labels[at]]
        minus_bit = self.rng.random(len(at)) < minus[latent[at],labels[at]]
        observation = np.zeros_like(latent)
        observation[at] = np.where(plus_bit==minus_bit,3,np.where(plus_bit,1,2))
        return np.bincount(4*latent+observation,minlength=D*4).reshape(D,4)


def signal_to_noise(law, method):
    """Mean and shot variance of one side's LOW estimator from the paid fitted marginal."""
    a = 1-law[:,0]
    u, v = (law[:,1]-law[:,2])/2, (law[:,1]+law[:,2])/4
    if method == "mmd":
        return u,(v-u*u)/LOW
    nonempty = 1-(1-a)**LOW
    ys = np.arange(1,LOW+1)[:,None]
    inv = (binom.pmf(ys, LOW, a)/ys).sum(0)
    conditional = u/a
    return nonempty*conditional, ((v/a-conditional**2)*inv
                                   + (1-nonempty)*nonempty*conditional**2)


def simulate_posterior(counts, rng):
    weights = rng.gamma(counts+.5, size=(OUTER,D,4))
    law = weights / weights.sum(-1,keepdims=True)
    low = rng.multinomial(LOW,law,size=(INNER,OUTER,D))
    high = low + rng.multinomial(HIGH-LOW,law,size=(INNER,OUTER,D))
    return low.reshape(-1,D,4), high.reshape(-1,D,4)


def predict(step, equal, pos, neg, rng):
    tau = 2*rng.beta(equal+.5, PAIRS-equal+.5, size=OUTER)-1
    pl,ph = simulate_posterior(pos,rng)
    nl,nh = simulate_posterior(neg,rng)
    out = {}
    for method in METHODS:
        losses = []
        for budget,p,m in ((LOW,pl,nl),(HIGH,ph,nh)):
            slopes = slope(p,budget,method,1.) - slope(m,budget,method,1.)
            q = np.concatenate([step.run(slopes[k:k+CHUNK])[0]
                                for k in range(0,len(slopes),CHUNK)]).reshape(INNER,OUTER)
            losses.append(((q-tau)**2).mean(0))
        deltas = losses[0]-losses[1]
        lo,hi = np.quantile(deltas,[.025,.975])
        mu_p,var_p = signal_to_noise((pos+.5)/(CANDIDATES+2),method)
        mu_n,var_n = signal_to_noise((neg+.5)/(CANDIDATES+2),method)
        snr = np.linalg.norm(mu_p-mu_n)/np.sqrt((var_p+var_n).sum())
        out[method] = dict(low=float(lo),high=float(hi),point=float(deltas.mean()),
                           action=HIGH if lo>MARGIN else LOW if hi< -MARGIN else 0,
                           snr=float(snr),snr_action=HIGH if snr<1 else LOW)
    return out


def run(seed, init, tick):
    (c,gates) = schedule(seed)[0][0]
    conditions, targets = controls(seed,SPLIT//2)
    model = generator(seed,init)
    step = FirstStep(model,conditions[c],gates,config("A","L1",False)["lr"])
    probes = shifted_probes(model,model.parameters_for(conditions[c],model.noise),gates)
    pilots = []
    for rep in range(PILOTS):
        prefix = [seed,52083,INITS.index(init),rep]
        device = ShotDevice(targets[c],probes,np.random.default_rng([*prefix,0]))
        row = dict(rep=rep)
        try:
            equal = device.paired_pauli()
            pos,neg = device.side("target"),device.side("model")
            row.update(equal=equal,pos=pos.tolist(),neg=neg.tolist(),
                       decisions=predict(step,equal,pos,neg,np.random.default_rng([*prefix,1])))
        except BudgetEnd:
            row.update(decisions={method:dict(action=0,snr_action=0) for method in METHODS})
        row["bill"] = device.bill
        pilots.append(row)
        tick((rep+1)/PILOTS)
    return dict(seed=seed,init=init,control=c,gates=gates.tolist(),caps=CAPS,pilots=pilots)


def main():
    torch.set_num_threads(1)
    folder = folder_path()
    folder.mkdir(parents=True,exist_ok=True)
    jobs = [(s,i,folder/f"{s}-{i}.json") for s in SEEDS for i in INITS]
    with FileLock(folder/"run.lock",timeout=0):
        todo = [job for job in jobs if not job[2].exists()]
        progress = Progress(len(jobs)-len(todo),len(jobs))
        try:
            for s,i,path in todo:
                label = f"paid probe {s} {i}"
                progress.show(label)
                save(path,run(s,i,lambda f:progress.show(label,f)))
                progress.done += 1
        except BaseException as exc:
            progress.show(f"stopped: {type(exc).__name__}",final=True)
            raise
        progress.show("complete",final=True)
    print(folder.relative_to(ROOT.parent).as_posix())


if __name__ == "__main__":
    main()
