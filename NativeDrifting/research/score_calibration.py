"""Check, score and verify the NATIVE-025 negative controls and perturbations."""
import argparse
from importlib.metadata import version
from multiprocessing import get_context, TimeoutError
import os
from pathlib import Path
import platform
import sys
import signal

for key in ("OMP_NUM_THREADS","NUMBA_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import run as io
from curve_progress import Progress
sys.path.insert(0, str(io.ROOT/"experiments"))
from scale_chain import paired, models, rng_for
from ensemble_score import score, similarity, within, METRICS, calibrated_error
from shared_circuits import circuits
from shared_training import bell_success

SPEC = io.read(io.ROOT/"research/protocols/NATIVE-025.json")
SIZE = SPEC["sample"]
NS = SPEC["sizes"]
MIX = ["p0","p25","p50","p75","p100"]
SHIFT = ["rz1","rz10","rz25"]
TESTS = MIX+SHIFT+["one"]


def fingerprint():
    return dict(spec=SPEC, python=platform.python_version(), packages={k:version(k) for k in SPEC["packages"]},
                files={k:io.digest(io.project_file(k).read_bytes()) for k in SPEC["files"]})


def calibration():
    file = io.project_file(SPEC["calibration"])
    if io.digest(file.read_bytes()) != SPEC["calibration_sha256"]:
        raise ValueError("Calibration source changed")
    old = io.read(file)
    assert old["signature"].startswith("8f53ac05fafcd185")
    def terms(p):
        return 1-p["dpp"], 1-p["dqq"], 1-p["dpq"]
    out = {}
    for n in NS:
        rows = [r for r in old["rows"] if r["n"]==n]
        if len(rows)!=24:
            raise ValueError("No calibration for this width")
        vals = np.array([terms(p) for r in rows for p in r["control"]["panels"]])
        baseline = float(np.mean(vals @ np.array([1.,1.,-2.])))
        out[str(n)] = dict(baseline=baseline)
        for source in ("control","self","qdm","ot"):
            x=[]
            for r in rows:
                pair = []
                for p in r[source]["panels"]:
                    a,b,c = terms(p)
                    pair.append([p["score"], (a+b-2*c)/(a+b), (a+b-2*c)/baseline])
                x.append(pair)
            x=np.array(x)
            out[str(n)][source] = {k:dict(mean=float(x[:,:,i].mean()),
                both=int((x[:,:,i].max(axis=1)<=SPEC["cut"]).sum())) for i,k in enumerate(METRICS)}
    return out


def table(x, y, n):
    f = paired(np.repeat(x,len(y),axis=0),np.tile(y,(len(x),1)),n)
    return similarity(f.reshape(len(x),len(y)))


def draw_panel(seed, n, p, w, panel, m):
    u,g,h = [rng_for(*seed,10,panel,i) for i in range(3)]
    a,b,z = p.draw(u,m),p.draw(g,m),w.draw(h,m)
    uniforms = rng_for(*seed,11,panel).random(m)
    pp,gg,zz,pg,pz,gz = [table(x,y,n) for x,y in ((a,a),(b,b),(z,z),(a,b),(a,z),(b,z))]
    candidates = {}
    for name,frac in zip(MIX,SPEC["mixed"],strict=True):
        mask = uniforms < frac
        cross = np.where(mask[None,:], pz, pg)
        inner = np.where(mask[:,None], np.where(mask[None,:],zz,gz.T), np.where(mask[None,:],gz,gg))
        candidates[name] = inner,cross
    # An output RZ commutes through the second layer's diagonal gates.
    # U -> RZ U preserves all within-student overlaps exactly.
    for name,delta in zip(SHIFT,SPEC["shifts"],strict=True):
        rotated=b.copy()
        rotated[:,4*n-1] += 2*np.arcsin(np.sqrt(delta))
        candidates[name] = gg,table(a,rotated,n)
    candidates["one"] = np.ones_like(gg),np.repeat(pg[:,:1],m,axis=1)
    return pp,candidates


def evaluate(job):
    n,i,baseline=job
    seed=SPEC["seed"],n,i
    p=models((*seed,1),n)[0]
    w=models((*seed,2),n)[0]
    r=rng_for(*seed,3)
    a,b=(p.draw(r,SPEC["norm"]) for _ in range(2))
    spread=float(np.sqrt(1-paired(a,b,n)).mean())
    out=dict(n=n,i=i,spread=spread,panels=[])
    for j in range(SPEC["panels"]):
        pp,candidates=draw_panel(seed,n,p,w,j,SIZE)
        one={}
        for m in (SPEC["prefix"],SIZE):
            aa=within(pp[:m,:m])
            one[str(m)]={name:score(aa,within(qq[:m,:m]),float(pq[:m,:m].mean()),
                                    spread=spread,baseline=baseline)
                         for name,(qq,pq) in candidates.items()}
        out["panels"].append(one)
    return out


def selfcheck():
    # Dense independent oracle, including mixed and rotated candidates.
    worst=0.
    sizes=[2,3,4,5]
    with Progress("Algebra and dense checks",len(sizes)) as bar:
        for n in sizes:
            seed=(SPEC["check_seed"],n,0)
            p,w=[models((*seed,j),n)[0] for j in (1,2)]
            m=12
            pp,cs=draw_panel(seed,n,p,w,0,m)
            a,b,z=[source.draw(rng_for(*seed,10,0,j),m) for j,source in enumerate([p,p,w])]
            mask=rng_for(*seed,11,0).random(m)
            def kernel(x,y):
                u,v=circuits(x,n),circuits(y,n)
                f=bell_success(np.repeat(u,m,axis=0),np.tile(v,(m,1,1)),False).reshape(m,m)
                return 1-np.sqrt(1-f)
            for key,(qq,pq) in cs.items():
                if key in MIX:
                    y=np.where((mask<SPEC["mixed"][MIX.index(key)])[:,None],z,b)
                elif key in SHIFT:
                    d=SPEC["shifts"][SHIFT.index(key)]
                    y=b.copy()
                    y[:,4*n-1]+=2*np.arcsin(np.sqrt(d))
                    assert np.allclose(bell_success(circuits(b,n),circuits(y,n),False),1-d,atol=1e-12,rtol=0)
                else:
                    y=np.repeat(b[:1],m,axis=0)
                ref=kernel(y,y)
                if key=="one":
                    ref[:]=1.
                worst=max(worst,abs(within(ref)-within(qq)),float(np.max(np.abs(kernel(a,y)-pq))))
                t=calibrated_error(pp*(2-pp),qq*(2-qq),pq*(2-pq),.2)
                assert abs(t-score(within(pp),within(qq),float(pq.mean()),spread=.7,baseline=.2)["T"])<1e-10
            bar.advance()
    if worst>1e-10:
        raise ValueError("Dense overlap mismatch")
    print("Maximum error",worst)
    return worst


def wilson(c,n):
    z=1.95996398454
    p=c/n
    a,b=p+z*z/(2*n),z*np.sqrt((p*(1-p)+z*z/(4*n))/n)
    return [float((a-b)/(1+z*z/n)),float((a+b)/(1+z*z/n))]


def summarize(rows,cal):
    summary={}
    for m in (SPEC["prefix"], SIZE):
        data={}
        for n in NS:
            block=[r for r in rows if r["n"]==n]
            count=len(block)
            assert count==SPEC["pairs"]
            # Resample independent pairs; retain both panels and all metrics together.
            ix=rng_for(SPEC["boot_seed"],n).integers(count,size=(SPEC["bootstrap"],count))
            result={}
            for key in TESTS:
                y=np.array([[[p[str(m)][key][k] for k in METRICS] for p in r["panels"]] for r in block])
                ok=y.max(axis=1)<=SPEC["cut"]
                means=y.mean(axis=1)
                rate=ok.astype(float)
                diff=rate-rate[:,[0]]
                ci=np.percentile(means[ix].mean(axis=1),[2.5,97.5],axis=0)
                dc=np.percentile(diff[ix].mean(axis=1),[2.5,97.5],axis=0)
                result[key]={}
                for i,method in enumerate(METRICS):
                    passed=int(ok[:,i].sum())
                    result[key][method]=dict(mean=float(means[:,i].mean()),ci=ci[:,i].tolist(),
                        passed=passed,wilson=wilson(passed,count),minus_S=float(diff[:,i].mean()),
                        paired95=dc[:,i].tolist())
            result["checks"]={}
            for metric in METRICS:
                x=np.array([result[k][metric]["mean"] for k in MIX])
                mx=float(abs(x-np.square(SPEC["mixed"])).max())
                result["checks"][metric]=dict(maxerr=mx,ordered=bool(np.all(np.diff(x)>0)),
                    correct=result["p0"][metric]["passed"]>=46,
                    wrong=result["p100"][metric]["passed"]<=2,
                    collapsed=result["one"][metric]["passed"]<=2,
                    half=result["p50"][metric]["passed"]<=8,calibrated=mx<=.10)
            data[str(n)]=result
        summary[str(m)]=data
    decisions={}
    for method in METRICS:
        failed={n:[k for k,v in a["checks"][method].items() if k!="maxerr" and not v]
                for n,a in summary[str(SIZE)].items()}
        decisions[method]={n:f for n,f in failed.items() if f}
    return dict(calibration=cal,by_panel=summary,failed=decisions,
                units=len(rows),base_events=len(rows)*(2*SPEC["norm"]+SPEC["panels"]*3*SIZE),
                derived_events=len(rows)*SPEC["panels"]*len(SHIFT)*SIZE,
                exact_overlaps=len(rows)*(SPEC["norm"]+SPEC["panels"]*9*SIZE**2))


def init_worker():
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def run(action,folder,sig,cal):
    rows=[]
    tasks=[]
    def load(path,n,i):
        x=io.read(path)
        body=x["body"]
        if (x["sha256"]!=io.digest(io.canonical(body)) or body["sig"]!=sig
                or (body["row"]["n"],body["row"]["i"])!=(n,i)):
            raise ValueError(f"Invalid receipt {path}")
        return body["row"]
    for n in NS:
        for i in range(SPEC["pairs"]):
            path=folder/f"n{n:02}-p{i:03}.json"
            if path.is_file() or action=="verify":
                rows.append(load(path,n,i))
            else:
                tasks.append((n,i,cal[str(n)]["baseline"]))
    if tasks:
        tasks.sort(reverse=True)
        with Progress("Score frozen controls",len(tasks)+len(rows),len(rows),
                      sum(n for n,i,b in tasks)) as bar:
            with get_context("spawn").Pool(SPEC["workers"],initializer=init_worker) as pool:
                it=pool.imap_unordered(evaluate,tasks)
                while True:
                    try:
                        row=it.next(.3)
                    except TimeoutError:
                        bar.show()
                        continue
                    except StopIteration:
                        break
                    n,i=row["n"],row["i"]
                    body=dict(sig=sig,row=row)
                    path=folder/f"n{n:02}-p{i:03}.json"
                    io.publish(path,dict(body=body,sha256=io.digest(io.canonical(body))))
                    rows.append(load(path,n,i))
                    bar.advance(weight=n)
    rows.sort(key=lambda r:(r["n"], r["i"]))
    with Progress("Rebuild summary",1) as bar:
        result=summarize(rows,cal)
        if action=="run":
            io.publish(folder/"summary.json",result)
        if io.canonical(io.read(folder/"summary.json"))!=io.canonical(result):
            raise ValueError("Invalid summary")
        bar.advance()
    print(folder,"verified",len(rows),"pairs. Failed gates:",result["failed"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("check","run","verify"))
    parser.add_argument("--confirm",action="store_true")
    args=parser.parse_args()
    meta=fingerprint()
    sig=io.digest(io.canonical(meta))
    folder=io.ROOT/"runs"/SPEC["card"]/sig[:16]
    cal=calibration()
    if args.action=="check":
        error=selfcheck()
        folder.mkdir(exist_ok=True,parents=True)
        io.publish(folder/"manifest.json",meta)
        io.publish(folder/"calibration.json",cal)
        io.publish(folder/"check.json",dict(sig=sig,maxerr=error))
        print("Locked",folder)
    else:
        if args.action=="run" and not args.confirm:
            parser.error("Use --confirm after calibration lock")
        if (io.read(folder/"manifest.json")!=meta or io.read(folder/"calibration.json")!=cal
                or io.read(folder/"check.json")["sig"]!=sig):
            raise ValueError("Invalid calibration lock")
        run(args.action,folder,sig,cal)
