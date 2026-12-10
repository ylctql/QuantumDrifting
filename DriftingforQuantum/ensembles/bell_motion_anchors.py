"""Reconstruct the two historical Adam branch points for the BELL-004 design."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

from bell_exact_update import CHECKPOINTS, ROOT, SEEDS, INITS, SPLIT, STEPS, fields, snapshot
from bell_shot_sweep import (D, Progress, config, controls, generator, np, probabilities, read,
                            refpath, sample_side, save, shifted_probes, torch)
from filelock import FileLock

TIMES = (32,416)
ORIGINS = ("exact","b12-rep1")
PROJECT = ROOT.parent
SWEEP = ROOT/"results"/"bell-shots-dev-ae33b518fc48"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reference(seed,init,origin):
    if origin=="exact":
        return refpath(seed,init,"drift","exact")
    return SWEEP/f"{seed}-{init}-drift-12-1.json"


def state_hash(model,opt,step):
    h = hashlib.sha256()
    for p in model.parameters():
        state = opt.state[p]
        if int(state["step"].item())!=step:
            raise ValueError("Adam clock mismatch")
        for t in (p,state["exp_avg"],state["exp_avg_sq"],state["step"]):
            h.update(t.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def replay(key, label, progress):
    seed,init,origin = key
    ref = read(reference(*key))
    cfg = config("A","L1",False)
    conditions,truth = controls(seed,SPLIT//2)
    model = generator(seed,init)
    opt = torch.optim.Adam(model.parameters(),lr=cfg["lr"])
    init_hash = hashlib.sha256(torch.nn.utils.parameters_to_vector(model.parameters()).detach().numpy().tobytes()).hexdigest()
    schedule = np.random.default_rng([seed,473])
    packets = [(int(schedule.integers(SPLIT)),schedule.integers(12,size=D)) for _ in range(STEPS)]
    schedule_hash = hashlib.sha256(b"".join(bytes([c,*g]) for c,g in packets)).hexdigest()
    if (init_hash,schedule_hash)!=(ref["initial_hash"],ref["schedule_hash"]):
        raise ValueError("Historical initialization or schedule mismatch")
    rng = np.random.default_rng([seed,25191,12,1])
    states = {}
    max_diff = 0.
    for t in range(TIMES[-1]+1):
        if t in CHECKPOINTS:
            got = snapshot(model,conditions,truth,cfg["lambda"])
            old = ref["snapshots"][str(t)]
            if set(got)!=set(old):
                raise ValueError("Archive snapshot schema changed")
            max_diff = max(max_diff,max(abs(got[k]-old[k]) for k in got))
            if max_diff>3e-6:
                raise ValueError(f"Archive mismatch at {key}/{t}: {max_diff}")
        if t in TIMES:
            states[t] = dict(model=copy.deepcopy(model.state_dict()),adam=copy.deepcopy(opt.state_dict()),
                             state_sha256=state_hash(model,opt,t),
                             next_packets=[(c,g.tolist()) for c,g in packets[t:t+4]])
        if t==TIMES[-1]:
            break
        c,g = packets[t]
        angles = model.parameters_for(conditions[c],model.noise)
        probes = shifted_probes(model,angles,g)
        if origin=="exact":
            slopes = fields(probes,truth[c],cfg)["drift_exact"]
        else:
            pos = sample_side(rng,probabilities(probes,truth[c]),12,cfg["lambda"],"drift")[0]
            neg = sample_side(rng,probabilities(probes,probes[0]),12,cfg["lambda"],"drift")[0]
            slopes = pos-neg
        loss = -(angles.reshape(D,12)[np.arange(D),g] * torch.as_tensor(12*slopes,dtype=angles.dtype)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
        opt.step()
        if t%8==0:
            progress.show(label,(t+1)/TIMES[-1])
    return dict(seed=seed,init=init,origin=origin,initial_hash=init_hash,schedule_hash=schedule_hash,
                states=states,archive_max_abs_diff=max_diff)


def run(sample):
    torch.set_num_threads(1)
    keys = [(s,i,o) for s in SEEDS for i in INITS for o in ORIGINS]
    files = [Path(__file__),PROJECT/"research/cards/BELL-004.md"] + [ROOT/(n+".py") for n in
             ("bell_exact_update","bell_shot_sweep","copy_cost_source","copy_cost_stage1",
              "copy_cost_training","projected_source","projected_circuit")] + [reference(*k) for k in keys]
    spec = dict(files={p.resolve().relative_to(PROJECT).as_posix():digest(p) for p in files},
                torch=str(torch.__version__),numpy=np.__version__,times=TIMES)
    sig = hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:12]
    folder = ROOT/"results"/("bell-motion-anchors-"+sig)
    folder.mkdir(parents=True,exist_ok=True)
    if sample:
        keys = [(SEEDS[0],i,o) for i in INITS for o in ORIGINS]
    with FileLock(folder/"run.lock",timeout=0):
        save(folder/"manifest.json",spec)
        todo = []
        for key in keys:
            stem = "-".join(map(str,key))
            bundle,receipt = folder/(stem+".pt"),folder/(stem+".json")
            if not receipt.exists() or not bundle.exists() or digest(bundle)!=read(receipt)["bundle_sha256"]:
                todo.append((key,bundle,receipt))
        progress = Progress(len(keys)-len(todo),len(keys))
        try:
            progress.show("replaying branch points")
            for key,bundle,receipt in todo:
                label = " ".join(map(str,key))
                started = time.perf_counter()
                row = replay(key,label,progress)
                tmp = bundle.with_suffix(".part")
                torch.save(row,tmp)
                restored = torch.load(tmp,map_location="cpu",weights_only=True)
                for t in TIMES:
                    st = restored["states"][t]
                    m = generator(key[0],key[1])
                    m.load_state_dict(st["model"])
                    opt = torch.optim.Adam(m.parameters(),lr=.012)
                    opt.load_state_dict(st["adam"])
                    if state_hash(m,opt,t)!=row["states"][t]["state_sha256"]:
                        raise ValueError("Restore changed the parameters or Adam history")
                tmp.replace(bundle)
                save(receipt,dict(seed=key[0],init=key[1],origin=key[2],times=TIMES,
                     archive_max_abs_diff=row["archive_max_abs_diff"],bundle_sha256=digest(bundle),
                     seconds=time.perf_counter()-started))
                progress.done += 1
        except BaseException as exc:
            progress.show("stopped "+type(exc).__name__,final=True)
            raise
        progress.show("anchors verified",final=True)
    print(folder)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope",choices=("sample","all"))
    run(parser.parse_args().scope=="sample")
