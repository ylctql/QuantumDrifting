"""Score unmodified author test outputs against the second-stage target samples."""
import argparse
from pathlib import Path
from benchmark import json,np,TASKS,threadpool_limits,evaluate,target,unit
from bench_data import archive

def main(repo,out):
    result={}
    for t in TASKS:
        states={"QuDDPM":archive(repo,t)[0]}
        if t=="cluster2":
            for name,folder in (("QuDT","qdt"),("QuGAN","qgan")):
                path,=(repo/"data"/folder).glob("*test[Gg]en*.npy")
                a=np.load(path,allow_pickle=False)
                states[name]=a[0] if a.ndim==3 else a
        result[t]={}
        for name,a in states.items():
            rows=[]
            for seed in range(7101,7109):
                refs=target(t,np.random.default_rng(seed+200006),400).reshape(4,100,-1)
                picks=np.random.default_rng(seed+700021)
                x=np.vstack([a[picks.choice(len(a),100,replace=False)] for _ in range(4)])
                rows.append(evaluate(t,unit(x.astype(complex)),refs))
            result[t][name]={"mean":np.mean(rows,axis=0).tolist(),"rows":rows}
    (out/"atlas_archive.json").write_text(json.dumps(result,indent=2))
    print({t:{m:round(a["mean"][0],6) for m,a in ms.items()} for t,ms in result.items()})

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("repo",type=Path);p.add_argument("--out",type=Path,default=Path("results"))
    a=p.parse_args()
    with threadpool_limits(1):main(a.repo,a.out)

