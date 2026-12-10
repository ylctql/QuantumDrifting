"""Score frozen paid decisions against a separately seeded BELL-002 measurement stream."""
import csv
import json
from scipy.stats import t

from bell_one_step import HIGH, INITS, LOW, METHODS, SEEDS, np, read, save
from bell_one_step_probe import CAPS, PILOTS, folder_path


def main():
    folder = folder_path()
    jobs = [(s,i,read(folder/f"{s}-{i}.json")) for s in SEEDS for i in INITS]
    cells, outcomes = [], {m:[] for m in METHODS}
    costs = {k:[] for k in CAPS}
    fractions = {k:[] for k in CAPS}
    for s,i,paid in jobs:
        score = read(folder.parent/f"{s}-{i}-0.json")
        assert len(paid["pilots"]) == PILOTS and paid["caps"] == CAPS
        for key in ("seed","init","gates","control"):
            assert paid[key] == score[key]
        for r in paid["pilots"]:
            for key,val in r["bill"].items():
                assert 0 <= val <= CAPS[key]
                costs[key].append(val)
                fractions[key].append(val/((HIGH-LOW)*score["expected_calls_per_unit_B"][key]))
        fallback = HIGH if i=="structured" else LOW
        for m in METHODS:
            met = score["metrics"][m]
            d, se = met["delta"],met["se"]
            oracle = HIGH if d>0 else LOW
            acts = [r["decisions"][m] for r in paid["pilots"]]
            chosen = np.array([a["action"] or fallback for a in acts])
            snr = np.array([a["snr_action"] or fallback for a in acts])
            covered = np.array([a["action"]!=0 for a in acts])
            direction = (chosen==HIGH).astype(int)-int(fallback==HIGH)
            gains = d*direction
            base = met["high"] if fallback==HIGH else met["low"]
            cell = dict(seed=s,init=i,method=m,reps=PILOTS,
                        recommendations=int(covered.sum()),correct=int(np.sum(covered & (chosen==oracle))),
                        actions_diff=int(np.sum(direction!=0)),gain=gains.mean(),risk=base-gains.mean(),
                        fallback_risk=base,snr_risk=np.where(snr==HIGH,met["high"],met["low"]).mean(),
                        intervals=sum("low" in a for a in acts),
                        contain_truth=sum(a.get("low",np.inf)<=d<=a.get("high",-np.inf) for a in acts),
                        se2_gain=gains.var(ddof=1)/PILOTS + (direction.mean()*se)**2)
            outcomes[m].append(cell)
            cells.append(cell)
    summary = dict(methods={},bills={k:dict(mean=np.mean(v),maximum=max(v),cap=CAPS[k],
                               max_fraction=max(fractions[k])) for k,v in costs.items()})
    for m,rows in outcomes.items():
        n = len(rows)*PILOTS
        rec = sum(r["recommendations"] for r in rows)
        ok = sum(r["correct"] for r in rows)
        source_gain = {s:float(np.mean([r["gain"] for r in rows if r["seed"]==s])) for s in SEEDS}
        gain = float(np.mean(list(source_gain.values())))
        margin = np.std(list(source_gain.values()),ddof=1)*t.ppf(.975,len(SEEDS)-1)/np.sqrt(len(SEEDS))
        summary["methods"][m] = dict(total=n,recommendations=rec,coverage=rec/n,wrong=rec-ok,
                    changed=sum(r["actions_diff"] for r in rows),
                    interval_truths=sum(r["contain_truth"] for r in rows),intervals=sum(r["intervals"] for r in rows),
                    risk=np.mean([r["risk"] for r in rows]),gain=gain,
                    snr_risk=np.mean([r["snr_risk"] for r in rows]),
                    fixed_case_mc_se=np.sqrt(sum(r["se2_gain"] for r in rows))/len(rows),
                    source_gain=source_gain,descriptive_source_t95=[gain-margin,gain+margin])
    with (folder/"scored.csv").open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(cells[0]))
        writer.writeheader()
        writer.writerows(cells)
    save(folder/"summary.json",summary)
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
