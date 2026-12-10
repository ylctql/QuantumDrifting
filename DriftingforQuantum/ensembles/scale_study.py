"""Tune the intrinsic drift on measured validation data, then test its size dependence."""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import hashlib
import itertools
import json
import math
from pathlib import Path
import time

from benchmark import Progress, save, measure_peak
import numpy as np
import torch
from filelock import FileLock
from scipy.special import hyp1f1
from threadpoolctl import threadpool_limits
from data import dataset
from evaluation import energy, write_csv
from models import Generator, augment_query, exp_map, horizontal, inner, overlap, product, EPS

HERE = Path(__file__).resolve().parent
TASKS = ("xxz", "phase_y")
# gamma, observable weight, geodesic step. One change per alternative.
CONFIG = {"default": (4., .15, .2), "broader": (2., .15, .2),
          "less_local": (4., .025, .2), "shorter": (4., .15, .05),
          "longer": (4., .15, .5)}
LR, BATCH = .001, 32


def pauli_actions(n):
    # Match data.observables(): X_i, ZZ_{i,i+1}, XX_{i,i+1}.
    index = torch.arange(2**n)
    masks = [1 << (n-1-i) for i in range(n)]
    shifts = [index ^ m for m in masks]
    signs = [torch.ones_like(index) for _ in masks]
    for a, b in zip(masks, masks[1:]):
        shifts.append(index)
        signs.append(1-2*((index.bitwise_and(a)!=0) ^ (index.bitwise_and(b)!=0)).long())
    for a, b in zip(masks, masks[1:]):
        shifts.append(index ^ a ^ b)
        signs.append(torch.ones_like(index))
    return torch.stack(shifts), torch.stack(signs).float()


def moments(x, actions):
    idx, sign = actions
    return (x.conj()[:, None, :] * x[:, idx] * sign).sum(-1).real


def field_or_mmd(x, ref, target, actions, config, mmd=False):
    gamma, weight, eta = config
    x = augment_query(x)
    q = x if mmd else x.detach().requires_grad_(True)
    mq = moments(q, actions)
    uniform = math.exp(-gamma)*float(hyp1f1(1, q.shape[1], gamma)) + weight

    def smooth(y):
        k = (gamma*(overlap(q,y)-1)).exp() + weight*(1+product(mq,moments(y,actions)))
        return (1-EPS)*k.mean(1) + EPS*uniform

    pos, neg = smooth(target), smooth(ref)
    if mmd:
        return 2*(neg-pos).mean()
    g, = torch.autograd.grad((pos.log()-neg.log()).sum(), q)
    with torch.no_grad():
        dest = exp_map(q, eta*horizontal(q,g))
    return (1-inner(x,dest).abs().square()).mean()


def attraction(x, target, actions, temperatures):
    # Previous Algorithm 2 in Gram coordinates; allow removal of the two
    # outer temperatures while keeping the same batch normalization.
    anchors = torch.cat([target,x.detach()])
    ma = moments(anchors,actions)
    cross = overlap(x,anchors) + .15*product(moments(x,actions),ma)
    b = len(target)
    with torch.no_grad():
        g = overlap(anchors,anchors) + .15*product(ma,ma)
        diag = g.diagonal()
        dist = (diag[b:,None]+diag[None,:]-2*g[b:]).clamp_min(0).sqrt()
        rows = torch.arange(len(x))
        dist[rows,b+rows] = 0.
        scale = dist.mean().clamp_min(1e-6)
        w = torch.zeros_like(dist)
        for t in temperatures:
            logits = -dist/(t*scale)
            logits[rows,b+rows] = -torch.inf
            a = (logits.softmax(0)*logits.softmax(1)).sqrt()
            p, neg = a[:,:b], a[:,b:]
            c = torch.cat([p*neg.sum(1,keepdim=True),-neg*p.sum(1,keepdim=True)],1)
            rms = ((c@g*c).sum(1).mean().clamp_min(1e-16)).sqrt()
            w += c/(len(temperatures)*rms*scale)
    return -(cross*w).sum(1).mean()


def score(model, target, task, seed):
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(seed+80000)
        a = model.sample(len(target)).numpy().astype(np.complex128)
    row = {"energy":energy(a,target)}
    if task == "phase_y":
        row["outside_code"] = float(np.mean(1-abs(a[:,0])**2-abs(a[:,-1])**2))
        phase_y = 2*np.imag(a[:,0].conj()*a[:,-1])
        row["positive_phase_fraction"] = float(np.mean(phase_y>0))
        row["branch_imbalance"] = abs(row["positive_phase_fraction"]-.5)
        row["mean_abs_logical_y"] = float(np.mean(abs(phase_y)))
    return row


def train(data, actions, method, config, seed, stops, stage, task, n):
    torch.manual_seed(seed+50000)
    model = Generator(2**n)
    opt = torch.optim.Adam(model.parameters(),lr=LR)
    rng = np.random.default_rng(seed+60000)
    source = torch.as_tensor(data["train"],dtype=torch.complex64)
    output = {}
    started = time.perf_counter()
    for j in range(1,max(stops)+1):
        y = source[rng.integers(len(source),size=BATCH)]
        x = model.sample(BATCH)
        if method.startswith("ar"):
            loss = attraction(x,y,actions,(.05,) if method=="ar_mid" else (.02,.05,.2))
        else:
            with torch.no_grad():
                ref = model.sample(BATCH)
            loss = field_or_mmd(x,ref,y,actions,CONFIG[config],mmd=method=="mmd")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
        opt.step()
        if j in stops:
            output[str(j)] = score(model,data["val" if stage=="tune" else "test"],task,seed)
    return dict(curve=output,seconds=time.perf_counter()-started)


def group(job):
    folder,stage,task,n,copies,seed,methods,stops = job
    name = f"{stage}-{task}-{n}-{copies}-{seed}"
    result = folder/f"{name}.json"
    if result.exists():
        return
    torch.set_num_threads(1)
    with threadpool_limits(1):
        cache = folder/f"data-{name}.npz"
        start = time.perf_counter()
        data = dataset(task,n,seed,96,48 if stage=="tune" else 0,256,copies,cache)
        out = dict(stage=stage,task=task,n=n,copies=copies,seed=seed,
                   data_seconds=time.perf_counter()-start,fidelity=float(data["recon_fidelity"]),methods={})
        actions = pauli_actions(n)
        for method,config in methods:
            # If the validator selects the default, its paired comparison is exactly zero.
            duplicate = method=="chosen" and config=="default" and "default" in out["methods"]
            if duplicate:
                out["methods"][method] = out["methods"]["default"]
            else:
                out["methods"][method] = train(data,actions,method,config,seed,stops,stage,task,n)
        out["peak_mib"] = measure_peak()
        save(result,out)


def run_jobs(pool, jobs, progress, phase):
    pending = {}
    for job in jobs:
        folder,stage,task,n,copies,seed,*_ = job
        if not (folder/f"{stage}-{task}-{n}-{copies}-{seed}.json").exists():
            pending[pool.submit(group,job)] = f"{task}/{n}q/{copies} copies/seed {seed}"
    while pending:
        finished,_ = wait(pending,timeout=.6,return_when=FIRST_COMPLETED)
        for f in finished:
            f.result()
            del pending[f]
            progress.done += 1
        if pending:
            progress.show(f"{phase}: {next(iter(pending.values()))}")


def records(folder, stage):
    return [json.loads(p.read_text()) for p in sorted(folder.glob(f"{stage}-*.json"))]


def select(folder):
    rows = []
    choices = {}
    for task in TASKS:
        subset = [r for r in records(folder,"tune") if r["task"]==task]
        means = {key:float(np.mean([r["methods"][key]["curve"]["400"]["energy"] for r in subset])) for key in CONFIG}
        choices[task] = min(means,key=means.get)
        rows.extend(dict(task=task,config=k,validation=v) for k,v in means.items())
    write_csv(folder/"validation.csv",rows)
    save(folder/"choices.json",choices)
    return choices


def summarize(folder):
    rows,paired = [],[]
    data = records(folder,"test")
    for key in sorted({(r["task"],r["n"],r["copies"]) for r in data}):
        task,n,copies = key
        rs = [r for r in data if (r["task"],r["n"],r["copies"])==key]
        for step in rs[0]["methods"]["default"]["curve"]:
            scores = {}
            for m in rs[0]["methods"]:
                vals = [r["methods"][m]["curve"][step] for r in rs]
                scores[m] = np.array([v["energy"] for v in vals])
                rows.append(dict(task=task,n=n,copies=copies,steps=step,method=m,seeds=len(rs),
                                 **{k:float(np.mean([v[k] for v in vals])) for k in vals[0]}))
            for left,right in (("chosen","default"),("chosen","ar"),("chosen","mmd"),("ar","ar_mid"),("default","ar")):
                if left not in scores or right not in scores:
                    continue
                delta = scores[left]-scores[right]
                lo,hi = np.quantile(np.random.default_rng(812).choice(delta,(10000,len(rs))).mean(1),[.025,.975])
                paired.append(dict(task=task,n=n,copies=copies,steps=step,left=left,right=right,
                                   difference=delta.mean(),ci_low=lo,ci_high=hi,wins=int((delta<0).sum())))
    write_csv(folder/"summary.csv",rows)
    write_csv(folder/"paired.csv",paired)


def main(mode, workers):
    digest = hashlib.sha256(b"".join((HERE/f).read_bytes() for f in
        ("scale_study.py","models.py","data.py","evaluation.py","benchmark.py"))).hexdigest()[:10]
    pilot = HERE/"results"/f"scale-pilot-{digest}"
    folder = HERE/"results"/f"scale-{mode}-{digest}"
    folder.mkdir(parents=True,exist_ok=True)
    tune_seeds, test_seeds = (2601,2602), tuple(range(2701,2706))
    settings = [(t,6,2048) for t in TASKS]+[("phase_y",4,512)]
    if mode=="scale":
        settings = [(t,n,32*2**n) for t,n in itertools.product(TASKS,(4,6,8))]
        settings += [("phase_y",4,2048),("phase_y",8,2048)]
        test_seeds = tuple(range(3701,3709))
    elif mode=="eight":
        # Same first two held-out seeds, optimizer and sample counts as the 4/6q pilot.
        settings = [("phase_y",8,8192)]
        test_seeds = (2701,2702)
    stops = (400,1200) if mode=="scale" else (400,)
    print(f"Results: {folder}",flush=True)
    with FileLock(str(folder/"active.lock"),timeout=0):
        if mode!="pilot" and not (pilot/"choices.json").exists():
            main("pilot",workers)
        tune_jobs = [(folder,"tune",t,6,2048,s,[(k,k) for k in CONFIG],(400,))
                     for t,s in itertools.product(TASKS,tune_seeds)] if mode=="pilot" else []
        total = len(tune_jobs)+len(settings)*len(test_seeds)
        done = len(list(folder.glob("tune-*.json")))+len(list(folder.glob("test-*.json")))
        progress = Progress(done,total)
        save(folder/"protocol.json",dict(config=CONFIG,lr=LR,batch=BATCH,exploration=EPS,
             tune_seeds=tune_seeds,test_seeds=test_seeds,conditions=settings,checkpoints=stops,
             train_count=96,validation_count=48,eval_count=256,workers=workers))
        progress.show("starting or resuming")
        try:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                run_jobs(pool,tune_jobs,progress,"measured validation")
                choices = select(folder) if mode=="pilot" else json.loads((pilot/"choices.json").read_text())
                save(folder/"choices.json",choices)
                jobs = []
                for task,n,copies in settings:
                    methods = [("default","default"),("chosen",choices[task]),("ar","default"),("mmd",choices[task])]
                    if task=="phase_y":
                        methods.append(("ar_mid","default"))
                    jobs.extend((folder,"test",task,n,copies,s,methods,stops) for s in test_seeds)
                run_jobs(pool,jobs,progress,"held-out comparison")
            summarize(folder)
            progress.show("complete",final=True)
        except BaseException as exc:
            progress.show(f"stopped ({type(exc).__name__}); completed groups saved",final=True)
            raise


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--mode",choices=("pilot","eight","scale"),default="scale")
    parser.add_argument("--workers",type=int,choices=(1,2,3,4),default=2)
    args=parser.parse_args()
    main(args.mode,args.workers)
