"""NATIVE-024 | one command for the tuning lock, paired comparison and OT forks."""
import argparse
from collections import defaultdict
from contextlib import nullcontext
import csv
import io as streams
import os
import sys
import time

for _key in ("NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import fair_jobs as fj
from fair_jobs import cj, old, io
import fair_scores as fs
import numpy as np
from curve_progress import Progress, clock
from curve_score import backend
from shared_circuits import CELLS


def save_text(path, content, verify):
    data = content.encode("utf-8-sig")
    if path.exists() or verify:
        if path.read_bytes() != data:
            raise ValueError(f"Output mismatch {path}")
        return
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def save_json(path, obj, verify):
    if verify or path.exists():
        if io.read(path) != obj:
            raise ValueError(f"Recomputed output differs: {path}")
    else:
        io.publish(path, obj)


def save_csv(path, rows, verify):
    out = streams.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    save_text(path, out.getvalue(), verify)


def stage(folder, sig, spec, jobs, pool, grader, norms, source_sig, interrupt_at=None):
    sub = folder/jobs[0].stage
    if pool:
        sub.mkdir(exist_ok=True)
    index = {j.key:j for j in jobs}
    if len(index) != len(jobs):
        raise ValueError("Duplicate jobs")
    rows = {}
    paths = list(sub.glob("*.json"))
    if paths:
        with Progress("Check "+sub.name, len(paths)) as bar:
            for p in paths:
                rows[p.stem] = fj.cached(p, sig, index[p.stem], spec)
                bar.advance()
    missing = [j for j in jobs if j.key not in rows]
    if not missing:
        return rows
    if not pool:
        raise ValueError(f"Missing {len(missing)} {sub.name} paths")
    limit = spec.get("cache_limit",1024 if spec.get("test") else None)
    with fj.exchange.cache(missing,pool,Progress,cj.consume,limit=limit) as handles:
        tasks = fj.batches(missing,spec,source_sig,handles)
        with Progress(sub.name, len(jobs), len(rows), sum(map(fj.cost,missing))) as bar:
            stream = pool.imap_unordered(fj.train_group, tasks)
            for group in cj.consume(stream, bar):
                for j, row, duration in group:
                    norm = norms[j.base,j.cell,j.instance]
                    fj.grade(j, row, grader, norm, spec)
                    fj.audit(j, row, spec)
                    io.publish(sub/(j.key+".json"), dict(row=row, sha256=old.signature([sig,j.stage,j.key,row])))
                    rows[j.key] = row
                    bar.advance(weight=fj.cost(j))
                    if interrupt_at == len(rows):
                        raise KeyboardInterrupt
    return rows


def accounting(jobs, rows, spec):
    grouped = defaultdict(list)
    for j in jobs:
        row = rows[j.key]
        for p in row["points"] + ([row["teacher_point"]] if row["teacher_point"] else []):
            cap = p.get("cap","teacher")
            b = p.get("executed", p["paid"])
            used = p["paid"]["teacher"]+p["paid"]["student"]
            total = b["teacher"]+b["student"]
            grouped[j.stage, j.rule, cap].append(dict(
                teacher=b["teacher"], student=b["student"], total=total, uncommitted=total-used,
                inverse=b["inverse"], teacher_handles=b["handles"][0], student_handles=b["handles"][1],
                peak=b["max_replay"], rejected=b["rejected"], updates=p["updates"],
                retained_bits=total*(CELLS[j.cell][1] if j.rule=="shadow" else 1),
                teacher_cx_known=b["teacher_cx"] or 0, unknown_teacher_cx=int(b["teacher_cx"] is None),
                student_cx=b["student_cx"], bell_cx=b["bell_cx"], reused=int(p.get("reused",False)),
                panel_student_events=2*j.panel, deploy_cx=4*(CELLS[j.cell][1]-1)))
    for (stage,rule,cap), items in grouped.items():
        yield dict(stage=stage, method=rule, cap=cap, paths=len(items),
                   **{key:(max if key=="peak" else sum)(x[key] for x in items) for key in items[0]})


def historical_tables(spec, jobs, folder, sig):
    # Read, never overwrite, the original scores. In tests generate synthetic anchors.
    tables = {}
    active = [j for j in jobs if j.k in spec["capacities"] and j.instance < spec["teachers"]
              and j.replica < spec["replicas"]]
    with Progress("Pair original", len(active)*len(spec["caps"])) as bar:
        for cap in spec["caps"]:
            current = {}
            for method in ("qdm","ot"):
                group = [j for j in active if j.rule==method]
                rows = {}
                for j in group:
                    rows[j.key] = ({"scores":[.2,.3]} if spec.get("test") else fj.historical(folder,sig,j.key,cap))
                    bar.advance()
                current["old_"+method] = fs.cube(spec, group, rows, lambda r:np.mean(r["scores"]))
            tables[cap] = current
    return tables


def summarize(spec, lock, jobs, rows, forks, branches, history):
    table, aux = [], []
    groups = {m:[j for j in jobs if j.rule==m] for m in spec["methods"]}
    complete = all(r["teacher_point"] is not None for r in rows.values())
    for i,cap in enumerate(spec["caps"]):
        arrays = {m:fs.cube(spec, js, rows, lambda r:np.mean(r["points"][i]["scores"]))
                  for m, js in groups.items()}
        arrays.update(history[cap])
        table += fs.comparisons(spec,"total",cap,arrays,"qdm")
    if complete:
        arrays = {m:fs.cube(spec, js, rows, lambda r:np.mean(r["teacher_point"]["scores"]))
                  for m, js in groups.items()}
        table += fs.comparisons(spec, "teacher", spec["teacher_cap"],arrays,"qdm")
    cap = spec["caps"][-1]
    a = history[cap]["old_ot"]
    fork = {"old_ot":a}
    for method in spec["forks"]:
        fork[method] = fs.cube(spec, [j for j in forks if j.rule==method],branches,
                               lambda r:np.mean(r["points"][0]["scores"]))
    table += fs.comparisons(spec, "fork", cap, fork, "old_ot")
    b,c,d = [fork[m] for m in spec["forks"]]
    effects = {name:fs.paired(x, np.zeros_like(a), fs.WEIGHTS) for name,x in
               (("decay",(b-a+d-c)/2),("self",(c-a+d-b)/2),("interaction",d-c-b+a))}
    primary = spec["caps"].index(spec["primary"])
    for cell,(family,n) in enumerate(CELLS):
        js = [j for j in groups["shadow"] if j.cell==cell]
        ex = [rows[j.key]["extras"] for j in js]
        item = dict(task=f"{family}-{n}q", paths=len(js), teacher_mean=float(np.mean([e["teacher"] for e in ex])))
        for tag in ("direct_rmse","generator_rmse"):
            for i in (0,1):
                item[tag+str(i+1)] = float(np.mean([np.asarray(e[tag])[:,i] for e in ex]))
        for m in ("shadow","qdm","ot"):
            item[m+"_S"] = float(np.mean([rows[j.key]["points"][primary]["scores"] for j in groups[m] if j.cell==cell]))
        item["physical_S"] = float(np.mean([e["physical"] for e in ex])) if cell in (4,7) else ""
        item["physical_CX"] = ex[0].get("deployment_cx","")
        aux.append(item)
    return table,aux,dict(**fs.verdict(spec,table,lock["challenger"]),fork_effects=effects,teacher_covered=complete)


def experiment(spec, info, folder, workers, verify=False):
    started = time.monotonic()
    sig = old.signature(info)
    if not verify:
        folder.mkdir(exist_ok=True, parents=True)
    save_json(folder/"manifest.json",info,verify)
    orig, legacy, directory, source_sig = fj.source(spec)
    if not spec.get("test"):
        old.verify(directory,orig,legacy,source_sig)
    if not verify:
        with Progress("CUDA",1) as bar:
            grader = fs.Grader(backend("cuda"),spec["panel_id"])
            bar.advance()
    else:
        grader = None
    norms = {} if spec.get("test") else old.denominators(directory,legacy,None)
    with (nullcontext(None) if verify else cj.pool(workers)) as pool:
        tune = fj.jobs_for(spec,"tune")
        if pool:
            norms.update(old.denominators(folder,tune,pool))
        tr = stage(folder,sig,spec,tune,pool,grader,norms,source_sig)
        lock = fs.select(spec,tune,tr)
        save_json(folder/"lock.json",lock,verify)
        print("Locked challenger =",lock["challenger"], flush=True)
        # Evaluation receipts are bound to the complete, reproducible tuning lock.
        esig = old.signature([sig,lock])
        jobs = fj.jobs_for(spec,"eval",lock)
        rows = stage(folder,esig,spec,jobs,pool,grader,norms,source_sig)
        forks = fj.jobs_for(spec,"fork")
        branches = stage(folder,esig,spec,forks,pool,grader,norms,source_sig)
    if not verify:
        # Re-open all receipts before publishing an aggregate. No duplicate training or scores.
        tr = stage(folder,sig,spec,tune,None,None,None,source_sig)
        if fs.select(spec,tune,tr) != lock:
            raise ValueError("Lock changed")
        rows = stage(folder,esig,spec,jobs,None,None,None,source_sig)
        branches = stage(folder,esig,spec,forks,None,None,None,source_sig)
    old.denominators(folder,tune,None)
    hist = historical_tables(spec,legacy,directory,source_sig)
    table,aux,summary = summarize(spec,lock,jobs,rows,forks,branches,hist)
    billing = [r for js,rs in ((tune,tr),(jobs,rows),(forks,branches)) for r in accounting(js,rs,spec)]
    if not spec.get("test"):
        legacy_summary = io.read(directory/"summary.json")
        save_json(folder/"original-020.json", legacy_summary, verify)
    reused = sum(max([0]+[p["cap"] for p in r["points"] if p["reused"]]) for r in rows.values())
    tune_reads = len(tune)*spec["primary"]
    paired_reads = len(jobs)*spec["caps"][-1]
    fork_reads = len(forks)*(spec["caps"][-1]-spec["primary"])
    summary.update(signature=sig, paths=dict(tune=len(tune),paired=len(jobs),fork=len(forks)),
                   tuning_reads=tune_reads, paired_reads=paired_reads, fork_additional=fork_reads,
                   prefix_reuse=reused, new_reads=tune_reads+paired_reads+fork_reads-reused,
                   scoring_student_events=sum(b["panel_student_events"] for b in billing),
                   physical_scoring_events=sum(2*j.panel for j in jobs if j.rule=="shadow" and j.cell in (4,7)))
    save_csv(folder/"comparison.csv",table,verify)
    save_csv(folder/"shadows.csv",aux,verify)
    save_csv(folder/"resources.csv",billing,verify)
    save_json(folder/"summary.json",summary,verify)
    print(f"Verified {sum(summary['paths'].values())} paths | {clock(time.monotonic()-started)} | {folder}", flush=True)
    print(summary["decision"], summary["primary"], "Lower than QDM:",summary["lower_than_qdm"])
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=("run","verify","check","bench"))
    parser.add_argument("--workers",type=int,default=12)
    args = parser.parse_args()
    if not 1 <= args.workers <= 32:
        parser.error("Choose 1 to 32 workers")
    spec = io.read(io.ROOT/fj.SPEC)
    info = fj.manifest(spec)
    folder = fj.ROOT/old.signature(info)[:16]
    if args.action in ("check","bench"):
        from fair_checks import checks, benchmark
        (checks if args.action=="check" else benchmark)(spec,info,args.workers)
    else:
        experiment(spec,info,folder,args.workers,args.action=="verify")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted | saved paths retained | rerun to resume", file=sys.stderr)
        sys.exit(130)
    except Exception as error:
        print(f"Failed | {type(error).__name__}: {error} | saved paths retained",file=sys.stderr)
        raise
