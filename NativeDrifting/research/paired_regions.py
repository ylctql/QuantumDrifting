"""Run the NATIVE-032 paired teacher test. Reuse NATIVE-031 resource and timing audits."""
import argparse
from concurrent.futures import FIRST_COMPLETED, wait
from importlib.metadata import version
from itertools import product
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

# This import sets one thread per numerical backend before NumPy / Numba load.
import normalization_curves as host
from normalization_curves import io, stable, executor, exclusive, file_for, require, Progress
import numpy as np
import normalization_checks as checks
import region_pair as pair
import local_drift as d
import regions_analysis as analysis
from shared_circuits import circuits, features, rng_for

SPEC = io.read(io.ROOT/"research/protocols/NATIVE-032.json")
ROOT = io.ROOT/"runs"/SPEC["card"]


def manifest():
    return dict(card=SPEC["card"], split=SPEC["split"], python=platform.python_version(),
                packages={k:version(k) for k in SPEC["packages"]},
                files={k:io.digest(io.project_file(k).read_bytes()) for k in SPEC["files"]})


def keys(cfg):
    # The 031 timing helper uses replicas=1 to sample one orientation of each pair.
    return list(product(reversed(cfg["widths"]),range(cfg["teachers"]),range(cfg["replicas"]),
                        cfg["modes"],cfg["alphas"]))


def load(folder, sig, cfg, key):
    obj = io.read(file_for(folder,key))
    body = obj["body"]
    require(stable(body)==obj["sha256"] and body["signature"]==sig and body["key"]==list(key),
            "Receipt checksum, signature or key mismatch")
    state = body["state"]
    host.audit(cfg,key,state)
    require(len(state["probe"])==2 and max(map(abs,state["probe"]))<=1, "Invalid joint response")
    for pt in state["points"]["total"]:
        require(all(0 <= v["wrong"] <= 1 for v in pt["panels"]), "Invalid crossed similarities")
    return state


def work(folder, sig, cfg, key, replay):
    if cfg["seed"]==SPEC["timing_seed"]:
        # The shared bench estimates six scoring points. Give it six total-budget points.
        cfg = dict(cfg, total=[0,8192,16384,32768,65536,131072], steps=[], teacher=[])
    start = perf_counter()
    state = pair.train(cfg,key)
    mid = perf_counter()
    pair.score(cfg,key,state)
    written = perf_counter()
    path = file_for(folder,key)
    if not replay:
        body = dict(key=list(key), signature=sig, state=state)
        io.publish(path,dict(sha256=stable(body), body=body))
    require(load(folder,sig,cfg,key)==state,"Non-deterministic replay")
    return dict(key=key,train=mid-start,score=written-mid,receipt=perf_counter()-written,
                digest=stable(state),size=path.stat().st_size,reads=state["executed"]["inverse"])


def warm():
    # Never touch a formal seed during compilation, short runs or hardware selection.
    cfg = dict(SPEC, seed=SPEC["check_seed"], total=[0,2048], panel=4, probe=4)
    for mode in ("site","local"):
        key = (6,0,0,mode,1)
        pair.score(cfg,key,pair.train(cfg,key))
    return host.os.getpid()


def available(folder,sig,cfg):
    todo = []
    for k in keys(cfg):
        if file_for(folder,k).is_file():
            load(folder,sig,cfg,k)
        else:
            todo.append(k)
    return todo


def finish(folder,sig,cfg,verify):
    records = []
    with Progress("Audit receipts and paired estimates", len(keys(cfg))+1) as prog:
        for k in keys(cfg):
            records.append((k,load(folder,sig,cfg,k)))
            prog.advance()
        report, tables = analysis.summarize(cfg,records)
        report.update(signature=sig, split=cfg["split"])
        require(report["totals"]["inverse"]==len(records)*cfg["total"][-1],"Training total")
        for name,payload in tables.items():
            path = folder/name
            if not verify and not path.exists():
                host.analysis.write_file(path,payload)
            require(path.read_bytes()==payload,"Table mismatch "+name)
        if not verify:
            io.publish(folder/"summary.json",report)
        require(io.read(folder/"summary.json")==report, "Report mismatch")
        prog.advance()
    return report


def site_reference(cfg, n, a):
    """Reproduce the fixed-site step from dense matrices, independently of site_success."""
    p = pair.teachers(cfg["seed"],n,0)[1]
    w = d.models((cfg["seed"],n,91),n)[1].weights
    def streams():
        return [rng_for(cfg["seed"], n, a, 78, i) for i in range(6)]
    bills = np.zeros((2,len(d.FIELDS)),np.int64)
    col = 3*n-1+2*n+1
    left, grad = pair.site_step(p,w,n,col,float(a),*streams(),100000,bills)
    z, bp, bq, prop, picks, bits = streams()
    design = features(z.random((8,3)),4)
    x = design@w
    dx = np.eye(6*n-2)[col]*np.pi/2
    query = [circuits(x+sign*dx,n) for sign in (0,1,-1)]
    raw = np.zeros((2,8))
    charged = np.zeros_like(bills)
    for side,(source,bank) in enumerate(((p,bp),(w,bq))):
        b = charged[side]
        for r in range(8):
            for _ in range(4):
                i = picks.integers(0,4)  # second-layer edge 1-2 reaches 0 through 3
                for attempt in range(512):
                    b[d.HANDLES] += 1
                    b[d.RETRY] += int(attempt>0)
                    y = circuits(features(bank.random((1,3)),4)@source,n)[0]
                    k = prop.poisson(2)
                    assert k<=120
                    b[d.SCREEN] += k
                    b[d.PEAK] = max(b[d.PEAK],k)
                    if np.all(bits.random(k) < checks.dense(query[0][r],y,n)[1][i]):
                        b[d.ACCEPT] += 1
                        b[d.SHIFTS] += 8
                        b[d.PEAK] = max(b[d.PEAK],k+8)
                        for j,sign in [(1,1),(2,-1)]:
                            raw[side,r] += sign*np.count_nonzero(
                                bits.random(4)<checks.dense(query[j][r],y,n)[1][i])/4
                        break
                    b[d.REJECT] += 1
                    if not a:
                        b[d.ZERO] += 1
                        break
    np.testing.assert_array_equal(bills,charged)
    assert 100000-left == bills[:,:2].sum()
    return float(np.max(abs(grad-design.T@(raw[0]-raw[1])/8)))


def marginal_test(cfg):
    marginal = dense_err = 0.
    for n in cfg["widths"]:
        rng = rng_for(cfg["seed"],n,336)
        p,q = pair.teachers(cfg["seed"],n,0)
        for _ in range(5):
            z = features(rng.random((1,3)),4)[0]
            refl = z.copy()
            refl[1] *= -1
            u = rng.normal(size=6*n-2)
            vals = [z@p,z@q,refl@q]
            f = np.array([[d.site_success(u,y,n,i) for i in range(n)] for y in vals])
            same = np.r_[f[1,:n//2],f[2,n//2:]]
            marginal = max(marginal,float(np.max(abs(f[0]-same))))
            if n == 6:
                U,*targets = circuits(np.stack([u]+vals),n)
                actual = np.array([checks.dense(U,y,n)[1] for y in targets])
                dense_err = max(dense_err,float(np.max(abs(f-actual))))
    return marginal,dense_err


def check(sig,folder):
    small = dict(SPEC,seed=SPEC["check_seed"],teachers=1,total=[0,4096,16384],panel=8,probe=16)
    all_keys = keys(small)
    with Progress("Check probabilities, bills, prefixes and replay",len(all_keys)+4) as prog:
        warm()
        prog.advance()
        marginal,dense_err = marginal_test(small)
        prog.advance()
        site_err = max(site_reference(small,6,a) for a in (0,1))
        inherited = max(checks.reference(small,6,32,m,a) for a in (0,1) for m in ("local","global"))
        require(max(marginal,dense_err,site_err,inherited)<=1e-10, "Dense check")
        prog.advance()
        with TemporaryDirectory(dir=folder) as temp:
            tmp = Path(temp)
            for i,key in enumerate(all_keys):
                work(tmp,sig,small,key,False)
                state = load(tmp,sig,small,key)
                if i==0:
                    require(len(available(tmp,sig,small))==len(all_keys)-1,"Resume")
                short = pair.train(dict(small,total=[0,4096]),key)
                ref = dict(state["points"]["total"][1])
                ref.pop("panels")
                require(short["points"]["total"][-1]==ref,"Mismatched budget prefix")
                work(tmp,sig,small,key,True)
                prog.advance()
            path = file_for(tmp,all_keys[-1])
            obj = io.read(path)
            obj["body"]["state"]["executed"]["inverse"] -= 1
            path.write_bytes(io.canonical(obj))
            try:
                load(tmp,sig,small,all_keys[-1])
            except ValueError:
                pass
            else:
                raise ValueError("Corrupt receipt accepted")
            prog.advance()
    result = dict(signature=sig,seed=small["seed"],paths=len(all_keys),prefix_replay=True,
                  tamper_rejected=True,marginal=marginal,dense=dense_err,site=site_err,other=inherited)
    io.publish(folder/"checks.json",result)
    print(result)


def execute(action):
    man = manifest()
    sig = stable(man)
    folder, timing = ROOT/sig[:16], ROOT/"timing"/sig[:16]
    if action in ("check","bench"):
        timing.mkdir(parents=True,exist_ok=True)
        with exclusive(timing):
            if action=="check":
                check(sig,timing)
            elif (timing/"selection.json").exists():
                print(io.read(timing/"selection.json"))
            else:
                require(io.read(timing/"checks.json")["signature"]==sig,"Check first")
                checks.bench(sys.modules[__name__],sig,dict(SPEC,seed=SPEC["timing_seed"]),timing)
        return
    if action=="status":
        print(folder, len(keys(SPEC))-len(available(folder,sig,SPEC)),"/",len(keys(SPEC)))
        return
    if action=="run":
        folder.mkdir(parents=True,exist_ok=True)
    with exclusive(folder):
        if action=="run":
            io.publish(folder/"manifest.json",man)
        require(io.read(folder/"manifest.json")==man,"Manifest mismatch")
        todo = available(folder,sig,SPEC)
        if action!="run":
            require(not todo,"Missing paths")
        if action=="replay":
            todo = keys(SPEC)
        if todo:
            choice = io.read(timing/"selection.json")
            require(choice["signature"]==sig and choice==io.read(timing/"timing.json")["selection"],
                    "Mismatched timing")
            print(sig[:16], choice["kind"],choice["count"],flush=True)
            def weight(k):
                return choice["weight"][f"{k[0]}-{k[3]}-{k[4]}"]
            count = len(keys(SPEC))
            with Progress("Kernel warmup",1) as bar:
                warm()
                bar.advance()
            with executor(choice["kind"],choice["count"]) as pool, Progress(
                    "Paired teachers + global score",count,count-len(todo),sum(map(weight,todo))) as bar:
                pending = {pool.submit(work,folder,sig,SPEC,k,action=="replay"):k for k in todo}
                try:
                    while pending:
                        done,_ = wait(pending,timeout=.5,return_when=FIRST_COMPLETED)
                        for job in done:
                            job.result()
                            bar.advance(weight=weight(pending.pop(job)))
                        bar.show()
                except BaseException:
                    for job in pending:
                        job.cancel()
                    raise
        if action=="run" and not (folder/"summary.json").exists():
            finish(folder,sig,SPEC,False)
        report = finish(folder,sig,SPEC,True)
        print(folder,report["decision"],report["primary"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=["check","bench","run","verify","replay","status"])
    try:
        execute(cli.parse_args().action)
    except KeyboardInterrupt:
        sys.exit("Interrupted. Reuse valid complete trajectories.")
