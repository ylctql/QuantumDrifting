"""Posterior replay and coupled input substitutions for BELL-003."""
from bell_one_step import (CHUNK, D, HIGH, INITS, LOW, METHODS, SPLIT, FirstStep, controls,
                           features, generator, marginal_law, np, probabilities, schedule,
                           shifted_probes, slope, torch)
from bell_one_step_probe import CANDIDATES, INNER, MARGIN, OUTER, PAIRS, signal_to_noise

LEVELS = (32, 128, 512)
MASKS = ("paid", "tau", "target", "model", "target+tau", "model+tau", "target+model", "all")


def context(seed, init, score):
    schedule_rows, h = schedule(seed)
    c, gates = schedule_rows[0]
    if (h, c, gates.tolist()) != (score["schedule_hash"], score["control"], score["gates"]):
        raise ValueError("Archived and reconstructed schedule disagree")
    conditions, targets = controls(seed, SPLIT//2)
    model = generator(seed, init)
    import hashlib
    weights = torch.nn.utils.parameters_to_vector(model.parameters()).detach().numpy()
    if hashlib.sha256(weights.tobytes()).hexdigest() != score["initial_hash"]:
        raise ValueError("Archived and reconstructed network disagree")
    step = FirstStep(model, conditions[c], gates, score["lr"])
    probes = shifted_probes(model, model.parameters_for(conditions[c], model.noise), gates)
    laws = [marginal_law(probabilities(probes, s), score["lam"])[0] for s in (targets[c],probes[0])]
    tau = float(np.mean(features(targets[c], ("ZXZ",))**2))
    np.testing.assert_allclose(tau, score["tau"], rtol=0, atol=1e-12)
    return step, laws, tau


def counts(rng, p):
    shape = (INNER, OUTER, D)
    return (rng.multinomial(LOW, p, size=shape), rng.multinomial(HIGH-LOW, p, size=shape))


def original_draws(pilot, rng):
    # Keep the historical order, including both multinomial calls before drawing the second law.
    equal = pilot["equal"]
    tau = 2*rng.beta(equal+.5, PAIRS-equal+.5, size=OUTER)-1
    laws, draws = [], []
    for key in ("pos", "neg"):
        w = rng.gamma(np.asarray(pilot[key])+.5, size=(OUTER,D,4))
        p = w / w.sum(-1,keepdims=True)
        laws.append(p)
        draws.append(counts(rng,p))
    return tau, laws, draws


def couple(rng, original, p, truth):
    """Keep the common mass of each categorical law; redistribute its excess to truth."""
    keep = np.minimum(1., np.divide(truth,p,out=np.ones_like(p),where=p>0))
    deficit = np.maximum(truth-p,0.)
    total = deficit.sum(-1,keepdims=True)
    dest = np.divide(deficit,total,out=np.zeros_like(p),where=total>0)
    dest[..., -1] = np.where(total[...,0]>0, dest[...,-1], 1.)
    kept = rng.binomial(original,keep)
    missing = (original-kept).sum(-1)
    return kept + rng.multinomial(missing,dest)


def readouts(step, sides, method):
    out = []
    for budget,col in ((LOW,0),(HIGH,1)):
        pp,nn = [s[col].reshape(-1,D,4) for s in sides]
        gradients = slope(pp,budget,method,1.)-slope(nn,budget,method,1.)
        out.append(np.concatenate([step.run(gradients[k:k+CHUNK])[0]
                                   for k in range(0,len(gradients),CHUNK)]).reshape(INNER,OUTER))
    return out


def budgets(pair):
    low,topup = pair
    return low, low+topup


def estimate(group_means):
    low,high = map(float,np.quantile(group_means,[.025,.975]))
    return dict(low=low, high=high, point=float(group_means.mean()),
                action=HIGH if low>MARGIN else LOW if high< -MARGIN else 0)


def check_replay(pilot, step, seed, init):
    rng = np.random.default_rng([seed,52083,INITS.index(init),pilot["rep"],1])
    tau,_,draws = original_draws(pilot,rng)
    sides = list(map(budgets,draws))
    for m in METHODS:
        ql,qh = readouts(step,sides,m)
        current = estimate(((ql-tau)**2).mean(0)-((qh-tau)**2).mean(0))
        (up,vp),(un,vn) = [signal_to_noise((np.asarray(pilot[k])+.5)/(CANDIDATES+2),m)
                            for k in ("pos","neg")]
        snr = float(np.linalg.norm(up-un)/np.sqrt((vp+vn).sum()))
        current.update(snr=snr, snr_action=HIGH if snr<1 else LOW)
        saved = pilot["decisions"][m]
        for k in ("action","snr_action"):
            if current[k] != saved[k]:
                raise ValueError(f"replay disagreement: {seed}/{init}/{pilot['rep']}/{m}/{k}")
        for k in ("point","low","high","snr"):
            np.testing.assert_allclose(current[k],saved[k],rtol=1e-9,atol=1e-11,
                                       err_msg=f"replay {seed}/{init}/{pilot['rep']}/{m}/{k}")


def decompose(y):
    # Correct Var_theta(E[Y|theta]) for the noise in the finite 512-draw group means.
    within = float(y.var(axis=0,ddof=1).mean())
    observed = float(y.mean(axis=0).var(ddof=1))
    between = observed-within/len(y)
    noise = within/INNER
    total = between+noise
    return dict(within=within, between=between, noise32=noise, total32=total,
                ratio=noise/total if total>1e-20 else None)


def run_pilot(pilot, ctx, seed, init, tick):
    step, truths, tau_true = ctx
    prefix = [seed,52083,INITS.index(init),pilot["rep"]]
    output = {m:{} for m in METHODS}
    blocks = LEVELS[-1]//INNER
    completed = 0
    for replica in (0,1):
        source = np.random.default_rng([*prefix,1] if not replica else [*prefix,3003,1])
        tau,laws,first = original_draws(pilot,source)
        extension = np.random.default_rng([*prefix,3003,replica,2])
        coupling = np.random.default_rng([*prefix,3003,replica,3])
        combinations = ((0,0),) if replica else ((0,0),(1,0),(0,1),(1,1))
        ys = {m:{k:[] for k in (("paid",) if replica else MASKS)} for m in METHODS}
        for b in range(blocks):
            draws = first if b==0 else [counts(extension,p) for p in laws]
            sides = [[budgets(x)] for x in draws]
            if not replica:
                for j in range(2):
                    swapped = [couple(coupling,x,laws[j],truths[j]) for x in draws[j]]
                    sides[j].append(budgets(swapped))
            for ti,mi in combinations:
                label,with_tau = {(0,0):("paid","tau"), (1,0):("target","target+tau"),
                                  (0,1):("model","model+tau"), (1,1):("target+model","all")}[ti,mi]
                for m in METHODS:
                    ql,qh = readouts(step,(sides[0][ti],sides[1][mi]),m)
                    ys[m][label].append((ql-tau)**2-(qh-tau)**2)
                    if not replica:
                        ys[m][with_tau].append((ql-tau_true)**2-(qh-tau_true)**2)
                completed += 1
                tick(completed/(5*blocks))
        for m in METHODS:
            paid = np.concatenate(ys[m]["paid"])
            tag = "outer_check" if replica else "primary"
            output[m][tag] = dict(var=decompose(paid),
                                  levels={str(k):estimate(paid[:k].mean(0)) for k in LEVELS})
            if not replica:
                # The first 32 samples must also match the separate reproduction stage.
                old = pilot["decisions"][m]
                current = output[m][tag]["levels"]["32"]
                np.testing.assert_allclose([current[k] for k in ("point","low","high")],
                                           [old[k] for k in ("point","low","high")],atol=1e-11,rtol=1e-9)
                if current["action"] != old["action"]:
                    raise ValueError("nested K=32 failed to reproduce the archived action")
                output[m]["substitutions"] = {k:estimate(np.concatenate(v).mean(0)) for k,v in ys[m].items()}
    return output
