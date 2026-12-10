"""Diagnose the discrepancy between the TFIM archive and fresh Born sampling."""
import argparse
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from bench_data import archive,haar,public_channels,score,target,unit

def audit(repo):
    task = "phase"
    channels = public_channels(str(repo),task)
    series = archive(repo,task).astype(complex)
    archive_choices = []
    worst = 0.
    ambiguous = 0
    for t in range(len(channels)-1,-1,-1):
        branches=np.einsum("aji,bi->baj",channels[t],unit(series[t+1]))
        probs=(abs(branches)**2).sum(2)
        f=abs((branches*unit(series[t])[:,None,:].conj()).sum(2))**2 / probs
        archive_choices.append(f.argmax(1))
        worst=max(worst,float(1-f.max(1).min()))
        ambiguous+=int((np.sum(f>1-1e-7,axis=1)!=1).sum())
    persistence=lambda a:float(np.mean(np.asarray(a)[1:]==np.asarray(a)[:-1]))
    output={"archive_adjacent_label_agreement":persistence(archive_choices),"worst_branch_infidelity":worst,
            "ambiguous_transitions":ambiguous,"n_transitions":len(archive_choices)*len(series[0])}
    for mode in ("fresh","reuse"):
        rows=[]
        for seed in range(5101,5109):
            rng=np.random.default_rng(seed+600018)
            refs=target(task,np.random.default_rng(seed+200006),400)
            x=haar(rng,400,16)
            fixed=rng.gumbel(size=(len(x),4))
            selected=[]
            for op in reversed(channels):
                branches=np.einsum("aji,bi->baj",op,x,optimize=True)
                probs=(abs(branches)**2).sum(2)
                g=fixed if mode=="reuse" else rng.gumbel(size=fixed.shape)
                idx=(np.log(np.maximum(probs,1e-100))+g).argmax(1)
                x=unit(branches[np.arange(len(x)),idx])
                selected.append(idx)
            stats=np.mean([score(task,a,b) for a,b in zip(np.split(x,4),np.split(refs,4),strict=True)],axis=0)
            rows.append([persistence(selected),*stats.tolist()])
        output[mode]={"mean_agreement_ot_obs_target":np.mean(rows,axis=0).tolist(),"rows":rows}
    return output

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("repo");p.add_argument("--out",default="results/phase_audit.json")
    a=p.parse_args()
    with threadpool_limits(1):
        output=audit(Path(a.repo))
    Path(a.out).write_text(json.dumps(output,indent=2))
    print(output["archive_adjacent_label_agreement"],output["ambiguous_transitions"])
    print({m:output[m]["mean_agreement_ot_obs_target"] for m in ("fresh","reuse")})

