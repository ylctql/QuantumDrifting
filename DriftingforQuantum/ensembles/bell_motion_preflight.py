"""Run the fixed, held-out-target-blind geometry preflight for BELL-004."""
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
import time

from bell_motion_geometry import (ANCHORS, Branch, Geometry, HIGH, INITS, LOW, METHODS, ORIGINS,
                                  PROJECT, ROOT, SPLIT, TIMES, digest, load_state, match_packet, np,
                                  public_conditions, read, tolerance, torch)
from bell_motion_anchors import Progress, save
from benchmark import measure_peak
from filelock import FileLock

REPS = 16
SEED = 48201
SPECS = PROJECT/"research/notes/BELL-004-preflight.md"


def folder_and_spec():
    files = [Path(__file__),ROOT/"bell_motion_geometry.py",ROOT/"bell_motion_anchors.py",
             ROOT/"bell_one_step.py",ROOT/"bell_exact_update.py",ROOT/"projected_source.py",
             ROOT/"copy_cost_training.py",ROOT/"projected_circuit.py",ROOT/"bell_shot_sweep.py",
             PROJECT/"research/cards/BELL-004.md",PROJECT/"research/notes/BELL-004-design.md",
             SPECS,ANCHORS/"manifest.json"]
    for i,o in product(INITS,ORIGINS):
        files.append(ANCHORS/f"{SEED}-{i}-{o}.json")
    spec = dict(inputs={p.relative_to(PROJECT).as_posix():digest(p) for p in files},
                reps=REPS,seed=SEED,mode=0,torch=str(torch.__version__),numpy=np.__version__)
    sig = hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:12]
    return ROOT/"results"/("bell-motion-preflight-"+sig),spec


def table(path,rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def summarize(folder, packets):
    flat = []
    for p in packets:
        tags = {k:p[k] for k in ("init","origin","t","packet")}
        for row in p["rows"]:
            r = {**tags,**{k:row[k] for k in ("method","budget","rep","r_e","r_f")}}
            for direction in ("e_at_f","f_at_e"):
                r.update({direction+"_"+k:v for k,v in row[direction].items()})
            r["pair_ok"] = all(row[k]["status"]=="ok" for k in ("e_at_f","f_at_e"))
            flat.append(r)
    table(folder/"matches.csv",flat)
    groups = []
    for o,m,b,t,i in product(ORIGINS,METHODS,(LOW,HIGH),TIMES,INITS):
        rows = [r for r in flat if (r["origin"],r["method"],r["budget"],r["t"],r["init"])==(o,m,b,t,i)]
        assert len(rows)==4*REPS
        stats = dict(origin=o,method=m,budget=b,t=t,init=i,n=len(rows),both=sum(r["pair_ok"] for r in rows))
        for dr,radius in (("e_at_f","r_f"),("f_at_e","r_e")):
            ok = [r for r in rows if r[dr+"_status"]=="ok"]
            stats[dr+"_ok"] = len(ok)
            stats[dr+"_max_abs_rad"] = max((r[dr+"_error_rad"] for r in ok),default=None)
            stats[dr+"_max_rel"] = max((r[dr+"_error_rad"]/r[radius] for r in ok),default=None)
        groups.append(stats)
    table(folder/"strata.csv",groups)
    gates = []
    for o,m,b,t in product(ORIGINS,METHODS,(LOW,HIGH),TIMES):
        g = [r for r in groups if (r["origin"],r["method"],r["budget"],r["t"])==(o,m,b,t)]
        rates = {r["init"]:r["both"]/r["n"] for r in g}
        gap = max(rates.values())-min(rates.values())
        gates.append(dict(origin=o,method=m,budget=b,t=t,**rates,gap=gap,
                          passed=bool(min(rates.values())>=.9 and gap<=.1+1e-12)))
    errors,rel,usage,failures = [],[],[],{}
    for r in flat:
        for dr,radius in (("e_at_f","r_f"),("f_at_e","r_e")):
            status = r[dr+"_status"]
            if status!="ok":
                k = dr+"/"+status
                failures[k] = failures.get(k,0)+1
                continue
            err = r[dr+"_error_rad"]
            errors.append(err)
            rel.append(err/r[radius])
            usage.append(err/tolerance(r[radius]))
    result = dict(primary_passed=all(g["passed"] for g in gates if
                                     (g["origin"],g["method"],g["budget"])==("exact","drift",LOW)),
                  gates=gates,pairs=len(flat),both=sum(r["pair_ok"] for r in flat),
                  accepted_roots=len(errors),failed_roots=failures,peak_mib=measure_peak(),
                  abs_rad_p50_p95_max=np.percentile(errors,[50,95,100]).tolist() if errors else [],
                  rel_p50_p95_max=np.percentile(rel,[50,95,100]).tolist() if rel else [],
                  max_fraction_of_tolerance=max(usage,default=None),
                  seconds={k:sum(p["timing"][k] for p in packets) for k in
                           ("scan_s","root_s","update_s","packet_s","wall_s")})
    table(folder/"gates.csv",gates)
    save(folder/"summary.json",result)
    print(json.dumps({k:v for k,v in result.items() if k!="gates"},indent=2))
    print(folder)


def main():
    torch.set_num_threads(1)
    folder,spec = folder_and_spec()
    folder.mkdir(parents=True,exist_ok=True)
    keys = list(product(INITS,ORIGINS,TIMES,range(4)))
    files = {k:folder/("{}-{}-{}-{}.json".format(*k)) for k in keys}
    with FileLock(folder/"run.lock",timeout=0):
        save(folder/"manifest.json",spec)
        old = {}
        for k,f in files.items():
            if f.exists():
                r = read(f)
                if r["signature"]!=folder.name or tuple(r[x] for x in ("init","origin","t","packet"))!=k or len(r["rows"])!=4*REPS:
                    raise ValueError(f"Invalid saved packet {f}")
                old[k] = r
        progress = Progress(len(old),len(keys))
        previous = None
        try:
            for k,f in files.items():
                if k in old:
                    continue
                init,origin,t,packet = k
                label = f"{init} {origin} t{t} p{packet+1}"
                progress.show(label)
                start = time.perf_counter()
                if k[:3]!=previous:
                    branch = Branch(SEED,init,t,load_state(SEED,init,origin,t))
                    geom = Geometry(branch,public_conditions(SEED)[SPLIT:])
                    previous = k[:3]
                rows,timing = match_packet(branch,geom,SEED,init,origin,t,packet,0,REPS)
                timing["wall_s"] = time.perf_counter()-start
                data = dict(signature=folder.name,init=init,origin=origin,t=t,packet=packet,rows=rows,timing=timing)
                save(f,data)
                old[k] = data
                progress.done += 1
            summarize(folder,[old[k] for k in keys])
        except BaseException as exc:
            progress.show("stopped "+type(exc).__name__,final=True)
            raise
        progress.show("preflight complete",final=True)


if __name__=="__main__":
    main()
