"""Second-stage test on disjoint sources after the first benchmark."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
from pathlib import Path
import time
from benchmark import (np,json,torch,threadpool_limits,TASKS,training,target,geometry,
                       evaluate,official_sample,key_for,train_checkpoints,generate)
from atlas import chart_stats,fit,draw,physics

ARMS=("register","drift","mmd","ot","frozen")
SEEDS={"dev":range(6101,6104),"test":range(7101,7109)}
def digests():
    return {x:hashlib.sha256(Path(__file__).with_name(x).read_bytes()).hexdigest()
            for x in ("atlas.py","atlas_benchmark.py","atlas-protocol.md","bench_data.py","models.py","benchmark.py")}

def job(repo,out,stage,task,seed):
    out=Path(out)
    torch.set_num_threads(1)
    choices=json.loads((out/"atlas-selection.json").read_text())["selected"][task] if stage=="test" else {}
    signature={"code":digests(),"selection":choices}
    path=out/f"atlas-{stage}-{task}-{seed}.json"
    if path.exists():
        assert json.loads(path.read_text())["signature"]==signature
        return
    with threadpool_limits(1):
        rng=lambda off:np.random.default_rng(seed+100003*off)
        data=training(repo,task,rng(1))
        refs=target(task,rng(2),400).reshape(4,100,-1)
        scores={}
        for k in (1,8):
            stats=chart_stats(data,k)
            for arm in ARMS:
                for beta in ((0,) if arm in ("ot","frozen") else (2,8)):
                    stops=(0,) if arm=="frozen" else (20,80)
                    if stage=="test":
                        _,cfg,step=json.loads(choices[arm])
                        if cfg!=[k,beta]: 
                            if not (arm=="frozen" and k==json.loads(choices["register"])[1][0]): continue
                        stops=(step,)
                    for step,model in fit(arm,beta,stats,data,seed,stops):
                        scores[key_for(arm,(k,beta),step)]=evaluate(task,draw(model,rng(3),400),refs)
        if stage=="test":
            prior=json.loads((out/"selection.json").read_text())["selected"][task]
            _,cfg,last=json.loads(prior["register"])
            _,net,_=next(train_checkpoints("register",tuple(cfg),data,seed,(last,)))
            scores["original_register"]=evaluate(task,generate(net,rng(3),400),refs)
            for name in ("neighbor","replay","gaussian"):
                k=json.loads(prior[name])[1][0]
                scores[name]=evaluate(task,geometry(name,data,k,rng(4),400),refs)
            scores["QuDDPM"]=evaluate(task,official_sample(repo,task,rng(6),400),refs)
            scores["physics"]=evaluate(task,physics(task,data,rng(9),400),refs)
            scores["truth"]=evaluate(task,target(task,rng(5),400),refs)
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"signature":signature,"scores":scores},allow_nan=False))
        tmp.replace(path)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("dev","test"));p.add_argument("repo")
    p.add_argument("--out",type=Path,default=Path("results"));p.add_argument("--workers",type=int,default=3)
    a=p.parse_args();start=time.monotonic()
    lock=a.out/"atlas-selection.json"
    if a.stage=="test" and json.loads(lock.read_text())["code"]!=digests(): raise ValueError("changed lock")
    jobs=[(t,s) for s in SEEDS[a.stage] for t in TASKS]
    with ProcessPoolExecutor(a.workers) as ex:
        tasks=[ex.submit(job,a.repo,str(a.out),a.stage,t,s) for t,s in jobs]
        for done,future in enumerate(as_completed(tasks),1):
            future.result()
            if done%5==0:print(f"atlas {a.stage} {done}/{len(jobs)} in {time.monotonic()-start:.0f}s",flush=True)
    if a.stage=="dev":
        selections={}
        for t in TASKS:
            rows=[json.loads((a.out/f"atlas-dev-{t}-{s}.json").read_text())["scores"] for s in SEEDS["dev"]]
            means={k:np.mean([r[k][0] for r in rows]) for k in rows[0]}
            selections[t]={arm:min((k for k in means if json.loads(k)[0]==arm),key=means.get) for arm in ARMS}
        output={"code":digests(),"selected":selections}
        if lock.exists() and json.loads(lock.read_text())!=output:raise ValueError("lock mismatch")
        lock.write_text(json.dumps(output,indent=2))

if __name__=="__main__":main()

