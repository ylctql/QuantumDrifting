"""Target-anchor billing at the final selected chart generator, after model selection."""
import argparse
from pathlib import Path
from benchmark import json,np,torch,threadpool_limits,training,TASKS
from atlas import chart_stats,fit,draw

def main(repo,out):
    selected=json.loads((out/"atlas-selection.json").read_text())["selected"]
    rows=[]
    for task in TASKS:
        _,(k,beta),step=json.loads(selected[task]["register"])
        for seed in range(7101,7109):
            data=training(repo,task,np.random.default_rng(seed+100003))
            model=next(fit("register",beta,chart_stats(data,k),data,seed,(step,)))[1]
            rng=np.random.default_rng(seed+800024)
            q=draw(model,rng,24)
            fidelity=np.clip(abs(q.conj()@data.T)**2,0,1)
            h=np.exp(beta*(fidelity-1)).mean(1)
            candidates=rng.integers(len(data),size=(len(q),128))
            proposals=np.take_along_axis(fidelity,candidates,axis=1)
            n=rng.poisson(beta,size=proposals.shape)
            accepted=rng.binomial(n,1-proposals)==0
            rows.append(dict(task=task,seed=seed,beta=beta,expected_target=float((2*(1+beta/h)).mean()),
                             accepted=int(accepted.sum()),attempted=int(accepted.size),tests=int(n.sum())))
    (out/"atlas_cost.json").write_text(json.dumps(rows,indent=2))
    print({t:round(np.mean([r["expected_target"] for r in rows if r["task"]==t]),1) for t in TASKS})

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("repo");p.add_argument("--out",type=Path,default=Path("results"))
    a=p.parse_args();torch.set_num_threads(1)
    with threadpool_limits(1):main(a.repo,a.out)

