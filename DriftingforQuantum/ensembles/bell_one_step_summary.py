"""Aggregate the sealed BELL-002 cells without treating schedules or starts as new sources."""
import argparse
import csv
import json

from scipy.stats import t
from bell_one_step import HIGH, INITS, LOW, METHODS, REPS, SEEDS, np, read, result_folder, save

MARGIN = 1e-4


def verify_sampler(folder):
    from bell_shot_sweep import sample_side
    from bell_one_step import (CHUNK, D, FirstStep, Progress, SPLIT, controls, generator,
                               probabilities, shifted_probes, torch)
    torch.set_num_threads(1)
    audits = []
    progress = Progress(0,8)
    try:
        for seed,init in ((48205,"structured"),(48208,"random")):
            r = read(folder/f"{seed}-{init}-0.json")
            cond,truth = controls(seed,SPLIT//2)
            c,g = r["control"],np.array(r["gates"])
            model = generator(seed,init)
            step = FirstStep(model,cond[c],g,r["lr"])
            probes = shifted_probes(model,model.parameters_for(cond[c],model.noise),g)
            pos,neg = probabilities(probes,truth[c]),probabilities(probes,probes[0])
            rng = np.random.default_rng([seed,56937])
            for method in METHODS:
                for b,key in ((LOW,"low"),(HIGH,"high")):
                    progress.show(f"legacy sampler {seed} {method} {b}")
                    costs, losses = [], []
                    for _ in range(4):
                        batch = []
                        for _ in range(CHUNK):
                            p,cp,*_ = sample_side(rng,pos,b,r["lam"],method)
                            m,cm,*_ = sample_side(rng,neg,b,r["lam"],method)
                            batch.append(p-m)
                            costs.append([cp,cm])
                        q,_ = step.run(np.array(batch))
                        losses.extend((q-r["tau"])**2)
                    observed = np.column_stack((losses,costs))
                    expected = [r["metrics"][method][key]] + [
                        b*r["expected_calls_per_unit_B"][x] for x in ("target","model")]
                    sem = observed.std(axis=0,ddof=1)/np.sqrt(len(observed))
                    sem[0] *= np.sqrt(1+len(losses)/r["n"])
                    z = (observed.mean(0)-expected)/sem
                    if np.max(abs(z))>6:
                        raise ValueError(f"legacy sampler mismatch {z}")
                    audits.append(dict(seed=seed,init=init,method=method,b=b,n=len(losses),
                                  loss_target_model_z=z.tolist()))
                    progress.done += 1
    except BaseException as exc:
        progress.show(f"stopped: {type(exc).__name__}",final=True)
        raise
    progress.show("verified",final=True)
    save(folder/"sampler-audit.json",audits)


def summarize(cells, method, indices):
    means, halves, variances = [], [], []
    rows = []
    # Each of the 16 paired differences has two tails. Use the smallest df across schedules.
    z = float(t.ppf(1-.05/(2*len(SEEDS)*len(INITS)), min(REPS[k] for k in indices)-1))
    for s in SEEDS:
        for init in INITS:
            records = [cells[s,init,k] for k in indices]
            ms = [r["metrics"][method] for r in records]
            arm = np.mean([[m["low"],m["high"]] for m in ms], axis=0)
            mean_delta = arm[0]-arm[1]
            np.testing.assert_allclose(mean_delta, np.mean([m["delta"] for m in ms]),atol=1e-12)
            se = np.linalg.norm([m["se"] for m in ms])/len(indices)
            means.append(arm)
            halves.append(np.mean([m["half_means"] for m in ms],axis=0))
            variances.append(se**2)
            rows.append(dict(seed=s,init=init,method=method, schedules=len(indices),
                             low=arm[0],high=arm[1],delta=mean_delta,se=se,
                             lower=mean_delta-z*se,upper=mean_delta+z*se))
    # source, init, arm; and source, init, half, arm
    arm = np.array(means).reshape(len(SEEDS),len(INITS),2)
    half = np.array(halves).reshape(len(SEEDS),len(INITS),2,2)
    delta = arm[:,:,0]-arm[:,:,1]
    rad = z*np.sqrt(variances).reshape(delta.shape)
    lo, hi = delta-rad, delta+rad
    # If the class always picks low, regret is max(delta,0); if high, max(-delta,0).
    def regret_bound(low_case, high_case):
        return np.minimum(np.maximum(low_case,0).mean(0), np.maximum(high_case,0).mean(0)).mean()
    group_means = arm.mean(0)
    class_arm = group_means.argmin(-1)
    risks = dict(fixed_low=arm[:,:,0].mean(),fixed_high=arm[:,:,1].mean(),
                 historical=group_means[range(len(INITS)),[int(i=="structured") for i in INITS]].mean(),
                 class_only=group_means.min(-1).mean(),oracle=arm.min(-1).mean())
    idx = np.arange(len(INITS))
    cf = []
    for k in range(2):
        train, test = half[:,:,k,:], half[:,:,1-k,:]
        group = train.mean(0).argmin(-1)
        both = train.argmin(-1)
        cf.append(test[:,idx,group].mean()-np.take_along_axis(test,both[:,:,None],axis=2).mean())
    sub = {}
    for i,init in enumerate(INITS):
        sub[init] = dict(low=group_means[i,0],high=group_means[i,1],high_wins=int((delta[:,i]>0).sum()),
                         class_budget=(LOW,HIGH)[class_arm[i]],avg_delta=delta[:,i].mean())
    out = dict(by_init=sub, risks=risks, gap=risks["class_only"]-risks["oracle"],
               gap_interval=[regret_bound(lo,-hi),regret_bound(hi,-lo)],
               split_gap=np.mean(cf),historical_gap=risks["historical"]-risks["oracle"],
               class_correct=int((arm.argmin(-1)==class_arm).sum()), simultaneous_t=z,
               practical_high=int((lo>MARGIN).sum()),practical_low=int((hi< -MARGIN).sum()))
    return out, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-sampler",action="store_true")
    args = parser.parse_args()
    folder = result_folder()
    if args.verify_sampler:
        verify_sampler(folder)
    cells = {}
    for s in SEEDS:
        for i in INITS:
            for k,n in enumerate(REPS):
                r = read(folder/f"{s}-{i}-{k}.json")
                assert (r["seed"],r["init"],r["schedule"],r["n"]) == (s,i,k,n)
                cells[s,i,k] = r
    results, all_rows = {}, []
    for design, indices in (("first", [0]), ("four", range(4))):
        results[design] = {}
        for method in METHODS:
            summary, rows = summarize(cells,method,indices)
            results[design][method] = summary
            all_rows.extend(rows)
    results["primary_expected_calls"] = {
        str(b): {key: np.mean([r["expected_calls_per_unit_B"][key]*b for r in cells.values()
                               if r["schedule"]==0])
                 for key in ("target","model","inverse")} for b in (LOW,HIGH)}
    results["audit_max"] = {key: max(a[key] for r in cells.values() for a in r["audits"].values())
                            for key in ("max_parameter_error","readout_error")}
    save(folder/"summary.json",results)
    with (folder/"paired.csv").open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    print(json.dumps(results,indent=2))


if __name__ == "__main__":
    main()
