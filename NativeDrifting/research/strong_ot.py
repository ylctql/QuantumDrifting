"""NATIVE-037. Add three finite-copy baselines without touching signed 024 files."""
import argparse
from contextlib import nullcontext
import os
import sys
import time

# Windows spawn imports NumPy before the 024 helpers reset the environment.
# Force BLAS initialization on the requested worker setting.
for _key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[_key] = os.getenv("NATIVE037_BLAS","1") if __name__=="__mp_main__" else "1"
import numpy as np
np.eye(2) @ np.eye(2)
import fair_baselines as fb
from fair_baselines import fs, fj, cj, old, io, Progress, clock, backend
from scipy.optimize import linear_sum_assignment
from strong_transport import advance

ROOT = io.ROOT/"runs/NATIVE-037"
SPEC = "research/protocols/NATIVE-037.json"
FILES = (SPEC, "research/cards/NATIVE-037.md", "experiments/strong_transport.py",
         "research/strong_ot.py", "research/strong_ot_checks.py")
AUX = ("match", "coverage99", "target_nearest", "student_nearest")


def settings():
    spec = io.read(io.ROOT/SPEC)
    prior = io.read(io.ROOT/fj.SPEC)
    for k in ("source", "tune", "eval", "tune_teachers", "teachers", "replicas",
              "capacities", "grid", "batch", "factor", "decay_after", "caps", "teacher_cap",
              "primary", "margin", "families", "panel_id", "split"):
        if prior[k] != spec[k]:
            raise ValueError(f"024 protocol mismatch: {k}")
    path = fj.ROOT/spec["history"][:16]
    manifest = fj.manifest(prior)
    if old.signature(manifest) != spec["history"] or io.read(path/"manifest.json") != manifest:
        raise ValueError("024 signature or environment changed")
    info = dict(files={f:io.digest(io.project_file(f).read_bytes()) for f in FILES},
                history=spec["history"], split=spec["split"], backend="cuda",
                inputs={k:io.digest((path/k).read_bytes()) for k in ("spread.json","lock.json","comparison.csv")})
    return spec, prior, path, info


def history(spec, prior, path):
    tune = fj.jobs_for(prior, "tune")
    norms = old.denominators(path, tune, None)
    _, original, directory, _ = fj.source(prior)
    norms.update(old.denominators(directory, original, None))
    lock = io.read(path/"lock.json")
    sig = old.signature([spec["history"], lock])
    jobs = [j for j in fj.jobs_for(prior, "eval", lock) if j.rule in spec["reuse"]]
    rows = {}
    with Progress("Verify 024", len(jobs)+len(tune)) as bar:
        tuning = {}
        for j in tune:
            tuning[j.key] = fj.cached(path/"tune"/(j.key+".json"), spec["history"], j, prior)
            bar.advance()
        if fs.select(prior, tune, tuning) != lock:
            raise ValueError("Historical tuning lock changed")
        for j in jobs:
            rows[j.key] = fj.cached(path/"eval"/(j.key+".json"), sig, j, prior)
            if rows[j.key]["teacher_point"] is None:
                raise ValueError("Missing historical teacher point")
            bar.advance()
    return jobs, rows, norms


def select(spec, jobs, rows):
    lock = fs.select(spec, jobs, rows)
    # 024 skips its first method (QDM); here all three methods are challengers.
    lock["challenger"] = min(spec["methods"], key=lock["risks"].get)
    return lock


def work(j):
    return cj.WEIGHT[j.cell][1] * (1.6 if j.rule=="cov" else 1.)


def train_group(args):
    group, spec, _, handle = args
    with fj.exchange.view(handle) as cache:
        prefix = None
        if len(group)>1 and group[0].budgets[0] > spec["decay_after"]:
            prefix = advance(group[0], spec["decay_after"], spec, cache=cache)
        out = []
        for j in group:
            state, passive, points = prefix, None, []
            cutoff = spec["teacher_cap"] if j.stage == "eval" else None
            for cap in j.budgets:
                state = advance(j, cap, spec, state, cutoff, cache)
                if state["paid_teacher"] is not None:
                    passive = state["paid_teacher"]
                points.append(fj.point(state, cap))
            out.append((j, dict(points=points, teacher_point=passive, reused_from="")))
        return out


def audit(j, row, spec):
    fj.audit(j, row, spec)
    t, s = (384,0) if j.rule=="cov" else (768,560)
    if bool(row["teacher_point"]) != (j.stage=="eval"):
        raise ValueError("Missing or unexpected teacher point")
    for p in row["points"]+([row["teacher_point"]] if row["teacher_point"] else []):
        b, n = p["paid"], p["updates"]
        cap = p.get("cap")
        expected = cap//(t+s) if cap else spec["teacher_cap"]//t
        if (n != expected or (b["teacher"], b["student"]) != (n*t,n*s)
                or b["handles"] != [8*n, 8*n if s else 0] or b["rejected"]
                or b["max_replay"] != (t//8 if n else 0)):
            raise ValueError(f"Step accounting failed: {j.key}")
        if cap:
            rem = cap - n*(t+s)
            end = p["executed"]
            if (end["teacher"] != n*t+min(t,rem) or end["student"] != n*s+max(0,rem-t)
                    or end["handles"] != [8*(n+int(rem>0)),8*(n+int(rem>=t)) if s else 0]
                    or end["max_replay"]>t//8 or end["rejected"]):
                raise ValueError(f"Prefix billing failed: {j.key}")


def stage(path, sig, spec, jobs, pool=None, grader=None, norms=None):
    sub = path/jobs[0].stage
    if pool:
        sub.mkdir(exist_ok=True)
    index = {j.key:j for j in jobs}
    if len(jobs)!=len(index):
        raise ValueError("Duplicate paths")
    rows = {}
    paths = list(sub.glob("*.json"))
    if paths:
        with Progress("Check "+sub.name,len(paths)) as bar:
            for p in paths:
                j = index[p.stem]
                row = fj.cached(p,sig,j,spec)
                audit(j,row,spec)
                rows[j.key] = row
                bar.advance()
    missing = sorted((j for j in jobs if j.key not in rows), key=work, reverse=True)
    if missing:
        if not pool:
            raise ValueError(f"Missing {len(missing)} paths in {sub}")
        limit = 5504 if jobs[0].stage=="tune" else 10928
        if spec.get("test"):
            limit = min(limit,8*(jobs[0].budgets[-1]//384+1))
        with fj.exchange.cache(missing,pool,Progress,cj.consume,limit=limit) as handles:
            tasks = fj.batches(missing,spec,None,handles)
            with Progress(sub.name,len(jobs),len(rows),sum(map(work,missing))) as bar:
                for group in cj.consume(pool.imap_unordered(train_group, tasks),bar):
                    for j, row in group:
                        fj.grade(j,row,grader,norms[j.base,j.cell,j.instance],spec)
                        audit(j,row,spec)
                        sha = old.signature([sig,j.stage,j.key,row])
                        io.publish(sub/(j.key+".json"),dict(sha256=sha,row=row))
                        rows[j.key] = row
                        bar.advance(weight=work(j))
    return rows


def paired_metrics(grader,j,weights,size):
    if size>j.panel:
        raise ValueError("Matching panel exceeds available events")
    ids = j.base,j.cell,j.instance
    n = fs.CELLS[j.cell][1]
    w = grader.upload(np.asarray(weights))
    values = []
    for panel in (0,1):
        a, _, cols = grader.target(*ids,panel,j.panel)
        z = grader.design(*ids,j.replica,j.k,panel,j.panel)[:size]
        b = grader.student(z,w,n)
        x, y = a[:size].reshape(size,-1), b.reshape(size,-1)
        if cols is not None:
            x,y = x[:,cols],y[:,cols]
        cost = np.clip(1.-grader.host(abs((x.conj() @ y.T)/(1<<n))**2),0.,1.)
        i,l = linear_sum_assignment(cost)
        nearest = cost.min(axis=1)
        values.append([cost[i,l].mean(), (nearest<.01).mean(), nearest.mean(), cost.min(axis=0).mean()])
    return np.array(values).T.tolist()


def auxiliary(path, sig, spec, jobs, rows, grader):
    sub = path/"match"
    if grader:
        sub.mkdir(exist_ok=True)
    result, missing = {}, []
    with Progress("Check match",len(jobs)) as bar:
        for j in jobs:
            p = sub/(j.key+".json")
            if p.exists():
                body = io.read(p)
                values = body["panels"]
                x = np.asarray(values)
                if (body["sha256"]!=old.signature([sig,j.key,rows[j.key],values])
                        or x.shape!=(len(spec["match_caps"]),4,2)
                        or not np.isfinite(x).all() or np.any((x<0)|(x>1))):
                    raise ValueError(f"Invalid matching metrics {j.key}")
                result[j.key] = values
            else:
                missing.append(j)
            bar.advance()
    if missing:
        if not grader:
            raise ValueError("Missing matching metrics")
        with Progress("OT256",len(jobs),len(result)) as bar:
            for j in missing:
                row = rows[j.key]
                values = [paired_metrics(grader,j,p["weights"],spec["match"]) for p in row["points"]
                          if p["cap"] in spec["match_caps"]]
                io.publish(sub/(j.key+".json"),dict(panels=values,sha256=old.signature([sig,j.key,row,values])))
                result[j.key] = values
                bar.advance()
    return result


def summarize(spec, jobs, rows, aux, lock):
    table = []
    methods = spec["reuse"]+spec["methods"]
    def add(section, cap, values, val):
        arrays = {m:fs.cube(spec,[j for j in jobs if j.rule==m],values,val) for m in methods}
        table.extend(fs.comparisons(spec,section,cap,arrays,"qdm"))
    for i,cap in enumerate(spec["caps"]):
        add("total",cap,rows,lambda r:np.mean(r["points"][i]["scores"]))
    add("teacher",spec["teacher_cap"],rows,lambda r:np.mean(r["teacher_point"]["scores"]))
    for i,cap in enumerate(spec["match_caps"]):
        for k,name in enumerate(AUX):
            add(name,cap,aux,lambda r:np.mean(r[i][k]))
    verdicts = {}
    for m in spec["methods"]:
        v = fs.verdict(spec,table,m)
        p = v["primary"]
        if p["lower"]>=-spec["margin"] and p["upper"]<=spec["margin"]:
            v["decision"]="within_margin"
        verdicts[m] = v
    return table,dict(split=spec["split"], challenger=lock["challenger"],
                      main=verdicts[lock["challenger"]], by_method=verdicts,
                      holds_against_all=all(v["decision"]=="qdm" for v in verdicts.values()))


def experiment(spec, prior, source, info, workers, verify):
    sig = old.signature(info)
    folder = ROOT/sig[:16]
    print("NATIVE-037", folder, flush=True)
    if not verify:
        folder.mkdir(parents=True,exist_ok=True)
    fb.save_json(folder/"manifest.json",info,verify)
    history_jobs,hist,norms = history(spec,prior,source)
    tune = fj.jobs_for(spec,"tune")
    grader = None
    with (nullcontext(None) if verify else cj.pool(workers)) as pool:
        if pool:
            with Progress("CUDA",1) as bar:
                grader = fs.Grader(backend("cuda"),spec["panel_id"])
                bar.advance()
        tuning = stage(folder,sig,spec,tune,pool,grader,norms)
        lock = select(spec,tune,tuning)
        fb.save_json(folder/"lock.json",lock,verify)
        print("Locked on tuning set:",lock["challenger"],flush=True)
        esig = old.signature([sig,lock])
        new = fj.jobs_for(spec,"eval",lock)
        rows = stage(folder,esig,spec,new,pool,grader,norms)
    if not verify:
        tuning = stage(folder,sig,spec,tune)
        if select(spec,tune,tuning)!=lock:
            raise ValueError("Tuning changed")
        rows = stage(folder,esig,spec,new)
    jobs = history_jobs+new
    rows.update(hist)
    aux = auxiliary(folder,esig,spec,jobs,rows,grader)
    if not verify:
        aux = auxiliary(folder,esig,spec,jobs,rows,None)
    table, outcome = summarize(spec,jobs,rows,aux,lock)
    check_history(table,source,spec)
    bills = [dict(r,historical_path=r["method"] in spec["reuse"])
             for js,rs in ((tune,tuning),(jobs,rows)) for r in fb.accounting(js,rs,spec)]
    outcome.update(signature=sig, historical_paths=len(hist),new_paths=len(new),
                   tuning_paths=len(tune), logical_new_reads=len(new)*spec["caps"][-1]+len(tune)*spec["primary"])
    fb.save_csv(folder/"comparison.csv",table,verify)
    fb.save_csv(folder/"resources.csv",bills,verify)
    fb.save_json(folder/"summary.json",outcome,verify)
    for m,v in outcome["by_method"].items():
        p = v["primary"]
        print(f"{m}  QDM-S minus S={p['delta']:+.5f} [{p['lower']:+.5f},{p['upper']:+.5f}]  {v['decision']}")
    print("Primary:",outcome["challenger"],outcome["main"]["decision"],
          "| QDM passed all three:",outcome["holds_against_all"])


def check_history(table,source,spec):
    import csv
    with (source/"comparison.csv").open(encoding="utf-8-sig",newline="") as f:
        data = {(r["cap"],r["group"],r["method"]):r for r in csv.DictReader(f) if r["section"]=="total"}
    for r in table:
        if r["section"]=="total" and r["method"] in spec["reuse"]:
            oldrow = data[str(r["cap"]),r["group"],r["method"]]
            if any(abs(float(oldrow[k])-r[k])>1e-12 for k in ("score","delta","lower","upper")):
                raise ValueError("Historical aggregate drift")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=["run","verify","check","bench"])
    args = parser.parse_args()
    start = time.monotonic()
    spec, prior, source, info = settings()
    if args.action in ("check","bench"):
        from strong_ot_checks import checks, benchmark
        (checks if args.action=="check" else benchmark)(spec,prior,source,info)
    else:
        workers = None
        if args.action=="run":
            setup = io.read(ROOT/"timing"/"selected.json")
            if setup["signature"]!=old.signature(info) or not setup["verified"]:
                raise ValueError("Timing was for a different implementation. Run check and bench.")
            workers = setup["workers"]
            os.environ["NATIVE037_BLAS"] = str(setup["blas"])
            print(f"CPU x{workers}, BLAS x{setup['blas']}, CUDA FP64 | estimated {setup['minutes']:.1f} min from scratch")
        experiment(spec,prior,source,info,workers,args.action=="verify")
    print("OK |",clock(time.monotonic()-start),flush=True)


if __name__=="__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Stopped | completed receipts preserved | repeat the same command to resume")
