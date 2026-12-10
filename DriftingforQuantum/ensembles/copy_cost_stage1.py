"""Run the resumable, CPU-only Bell copy-cost development experiment."""
import argparse
import gzip
import hashlib
import itertools
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import sys
import time

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import torch
from filelock import FileLock, Timeout
from threadpoolctl import threadpool_limits

from benchmark import Progress, measure_peak, save
from copy_cost_source import (Audit, Source, audit_read, controls, sample_bank, scoring_noise)
from copy_cost_training import train
from copy_cost_probe import probe_bank


ROOT = Path(__file__).resolve().parent
SOURCES = ("copy_cost_stage1.py", "copy_cost_source.py", "copy_cost_training.py", "copy_cost_probe.py", "projected_circuit.py",
           "projected_source.py", "data.py", "benchmark.py")
PROFILES = {
    "L1": dict(lambda_=1., batch=12, lr=.012, rule="ratio"),
    "L4": dict(lambda_=4., batch=12, lr=.012, rule="ratio"),
    "alternative": dict(lambda_=2., batch=8, lr=.006, rule="ratio"),
}


def config(arm, profile, smoke):
    data = PROFILES[profile].copy()
    data["lambda"] = data.pop("lambda_")
    if profile == "alternative":
        if arm == "A":
            data.update(rule="fixed_accept", batch=3)
        elif arm == "B":
            data.update(lr=.024)
        elif arm == "C":
            data.update(batch=24)
    if smoke:
        data["batch"] = min(data["batch"], 6)
    return data


def plan(smoke):
    return dict(seeds=[48201] if smoke else list(range(48201, 48209)),
                inits=["random"] if smoke else ["random", "structured"],
                budgets=[4096] if smoke else [2**14, 2**16, 2**20],
                modes=["addressed", "random"], pairs=2 if smoke else 12,
                model_cap=16384 if smoke else 262144, steps=12 if smoke else 1536,
                arms={a:list(PROFILES) if a in ("A","B","C") else ["L1"]
                      for a in ("A","B","C","label","moment")})


def signature(spec):
    h = hashlib.sha256(json.dumps(spec, sort_keys=True).encode())
    for f in SOURCES:
        h.update((ROOT/f).read_bytes())
    h.update(str((sys.version, *(version(x) for x in ("numpy","scipy","torch","qiskit")))).encode())
    return h.hexdigest()[:12]


def jobs(spec):
    for seed, access, budget, init in itertools.product(spec["seeds"], spec["modes"], spec["budgets"], spec["inits"]):
        for arm, profiles in spec["arms"].items():
            for profile in profiles:
                yield dict(seed=seed, access=access, budget=budget, init=init, arm=arm, profile=profile)


def key(j):
    return "-".join(str(j[t]) for t in ("seed","access","budget","init","arm","profile"))


def compile_analyzers(bases):
    from qiskit import QuantumCircuit, transpile
    from qiskit.transpiler import CouplingMap
    costs = []
    for rows in bases:
        qc = QuantumCircuit(3)
        qc.unitary(rows.conj(), range(3))
        compiled = transpile(qc, coupling_map=CouplingMap.from_line(3), basis_gates=["u","cx"],
                             initial_layout=[0,1,2], optimization_level=1, seed_transpiler=917)
        costs.append([int(compiled.count_ops().get("cx",0)), int(compiled.depth())])
    return costs


def get_bank(folder, j, states):
    prefix = folder/f"bank-{j['seed']}-{j['access']}-{j['budget']}"
    arrays, events, receipt = (prefix.with_suffix(x) for x in (".npz",".gz",".json"))
    build_seconds = 0.
    if not receipt.is_file():
        started = time.perf_counter()
        tmp = events.with_suffix(".gz.part")
        rng = np.random.default_rng([j["seed"], j["budget"], 481])
        with gzip.open(tmp, "wb", compresslevel=1) as stream:
            audit = Audit(stream)
            bank = sample_bank(states, j["access"], j["budget"], rng, audit)
        if audit.starts != j["budget"]:
            raise AssertionError("Bank bill mismatch")
        tmp.replace(events)
        tmp = arrays.with_suffix(".npz.part")
        with tmp.open("wb") as f:
            np.savez_compressed(f, basis=bank[0], moment=bank[1], coverage=bank[2])
        tmp.replace(arrays)
        analyzers = compile_analyzers(bank[0])
        build_seconds = time.perf_counter()-started
        save(receipt, dict(starts=audit.starts, counts=dict(audit.counts), event_bytes=events.stat().st_size,
                           array_bytes=arrays.stat().st_size, analyzer_cx_depth=analyzers, wall=build_seconds))
    with np.load(arrays) as data:
        bank = (data["basis"], data["moment"], data["coverage"])
    return bank, prefix.name, build_seconds


def execute(folder, j, spec, smoke):
    started = time.perf_counter()
    conditions, states = controls(j["seed"], spec["pairs"])
    split = 2*spec["pairs"]
    probes = probe_bank(folder,j["seed"],states[split:])
    ident = key(j)
    cfg = config(j["arm"], j["profile"], smoke)
    if j["arm"] in ("A","B"):
        events = folder/(ident+".gz")
        partial = folder/(ident+".gz.part")
        with gzip.open(partial, "wb", compresslevel=1) as stream:
            audit = Audit(stream)
            source = Source(states[:split], j["access"], np.random.default_rng([j["seed"], 483]), audit, j["budget"])
            result = train(j, cfg, conditions[:split], conditions[split:], states[split:], source, None, spec, probes)
        partial.replace(events)
        result["event_bytes"] = events.stat().st_size
    else:
        bank, bank_id, build_seconds = get_bank(folder, j, states[:split])
        result = train(j, cfg, conditions[:split], conditions[split:], states[split:], None, bank, spec, probes)
        result.update(bank=bank_id, bank_build_seconds=build_seconds, mean_coverage=float(bank[2].mean()))
    if max(result["end"]["model"],result["end"]["inverse"]) > spec["model_cap"] or result["end"]["target"] > j["budget"]:
        raise AssertionError("Budget exceeded")
    bill = result["model_bill"]
    standard = bill.get("model",0)+bill.get("inverse",0)-bill.get("bank_analyzer",0)
    hardware = dict(standard_circuits=standard, standard_logical_cz=2*standard, bank_cx=0,
                    bank_depth_sum=0)
    if "bank" in result and bill.get("bank_analyzer"):
        costs=json.loads((folder/(result["bank"]+".json")).read_text())["analyzer_cx_depth"]
        for c,(cx,depth) in enumerate(costs):
            uses=bill.get(f"bank_control_{c}",0)
            hardware["bank_cx"] += cx*uses
            hardware["bank_depth_sum"] += depth*uses
    result["circuit_bill"]=hardware
    elapsed = time.perf_counter()-started
    result.update(job=j, config=cfg, wall=elapsed, peak_mib=measure_peak())
    save(folder/(ident+".json"), result)


def checks():
    from projected_source import check_source
    from copy_cost_source import BudgetEnd, Meter
    from copy_cost_training import Backend, generator, kernel_side, shifted_probes
    from collections import Counter
    from tempfile import TemporaryDirectory
    check_source()
    conditions, states = controls(96611, 1)
    g = generator(96611, "structured")
    gates = np.arange(8)
    angles = g.parameters_for(conditions[0], g.noise)
    probes = shifted_probes(g, angles, gates)
    np.testing.assert_allclose(probes[0], g(conditions[0]).detach().numpy(), atol=1e-6)
    for arm in ("ratio", "mmd", "fixed_accept"):
        backend = Backend(Source(states, "addressed", np.random.default_rng(123), Audit(None), 5000000),
                          Meter(5000000), np.random.default_rng(234))
        stats = Counter()
        estimates = np.array([kernel_side(backend, True, 0, probes, gates, 1., 48, arm, stats) for _ in range(180)])
        f, plus, minus = [abs(x @ states[0].conj().T)**2 for x in probes]
        k = np.exp(f-1)
        exact = (k*(plus-minus)/2).mean(1)
        if arm != "mmd":
            exact /= k.mean(1)
        if np.any(abs(estimates.mean(0)-exact) > 5*estimates.std(0,ddof=1)/len(estimates)**.5+.002):
            raise AssertionError("Shifted force disagrees with exact expectation")
        expected = k.mean()
        if arm != "fixed_accept" and abs(stats["pos_accepted"]/stats["pos_proposals"]-expected) > .015:
            raise AssertionError("Poisson acceptance mismatch")
    with TemporaryDirectory() as d:
        path = Path(d)/"audit.gz"
        with gzip.open(path, "wb") as stream:
            audit = Audit(stream)
            source = Source(states, "random", np.random.default_rng(112), audit, 100000)
            group = []
            for _ in range(800):
                old = audit.starts
                source.query(0, probes[0], np.arange(8), "kernel", gates, np.arange(8)[:,None])
                group.append((audit.starts-old)/8)
            if abs(np.mean(group)-sum(1/j for j in range(1,9)))>.16:
                raise AssertionError("Random queue cost disagrees with coupon expectation")
            source.cap = audit.starts+3
            try:
                source.query(0, probes[0], np.full(8,-1), "kernel", gates, np.arange(8)[:,None])
            except BudgetEnd:
                assert audit.starts == source.cap
            else:
                raise AssertionError("Partial batch exceeded target cap")
        starts, counts = audit_read(path)
        if starts != audit.starts or counts != audit.counts:
            raise AssertionError("Audit replay failed")
    print("OK: source identities, gate circuit, shifted forces, acceptance, pooled queue, partial cap and audit replay.",flush=True)


def summarize(folder, spec, selected):
    import csv
    rows = []
    index = {}
    for j in selected:
        record = json.loads((folder/(key(j)+".json")).read_text())
        end = record["end"]
        bill = record["candidate_bill"]
        p = record["paid_probe"] or {}
        rows.append(dict(**j, **end, initial=record["snapshots"]["0"]["rmse"], steps=record["steps"],
                         stop=record["stop"], wall=record["wall"], peak_mib=record["peak_mib"],
                         bytes=record.get("event_bytes",0), bank_build_seconds=record.get("bank_build_seconds",0.),
                         pos_accepted=bill.get("pos_accepted"),pos_proposals=bill.get("pos_proposals"),
                         neg_accepted=bill.get("neg_accepted"),neg_proposals=bill.get("neg_proposals"),
                         unmatched=record.get("target_bill",{}).get("unmatched",0),
                         probe_gain=p.get("mean_gain"),probe_se=p.get("se_gain"),
                         probe_target=p.get("target"),probe_model=p.get("model"),probe_inverse=p.get("inverse"),
                         probe_distance=p.get("distance"),probe_matched=p.get("within_distance_tolerance"),
                         **record["circuit_bill"]))
        index[key(j)]=record
    name = "summary" if len(selected)==len(list(jobs(spec))) else "calibration"
    tmp = folder/(name+".csv.part")
    with tmp.open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(folder/(name+".csv"))
    paired=[]
    for j in selected:
        if j["arm"]!="A":
            continue
        a=index[key(j)]
        for arm in ("B","C"):
            b=index[key(dict(j,arm=arm))]
            pa,pb=a["paid_probe"],b["paid_probe"]
            delta=np.subtract(pa["paired_gains"],pb["paired_gains"]) if pa and pb else None
            paired.append(dict(**j,other=arm,rmse_A_minus_other=a["end"]["rmse"]-b["end"]["rmse"],
                               starts_A_minus_other=a["end"]["target"]-b["end"]["target"],
                               probe_gain_delta=float(delta.mean()) if delta is not None else None,
                               probe_paired_se=float(delta.std(ddof=1)/np.sqrt(len(delta))) if delta is not None else None,
                               matched=bool(pa and pb and pa["within_distance_tolerance"] and pb["within_distance_tolerance"]),
                               common_probe_target_once=pa["target"] if pa and pb else None))
    tmp=folder/(name+"-pairs.csv.part")
    with tmp.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(paired)
    tmp.replace(folder/(name+"-pairs.csv"))
    report = dict(completed=len(rows), all_jobs=len(list(jobs(spec))), peak_mib=max(r["peak_mib"] for r in rows),
                  wall_sum=sum(r["wall"] for r in rows), direct_ledger_bytes=sum(r["bytes"] for r in rows))
    if name=="calibration":
        # One representative seed/init for each calibrated (budget, access, arm,
        # profile). Scale by actual multiplicity; banks are shared across inits.
        all_jobs = list(jobs(spec))
        from collections import Counter
        def cell(j):
            return tuple(j[k] for k in ("budget","access","arm","profile"))
        freq = Counter(cell(j) for j in all_jobs)
        seen_banks=set()
        wall=storage=0.
        for r in rows:
            j=r
            factor=freq[cell(j)]
            elapsed=r["wall"]-r["bank_build_seconds"]
            ident=f"bank-{j['seed']}-{j['access']}-{j['budget']}"
            # Charge cached bank construction separately once per source/API/budget.
            if j["arm"]=="C" and j["profile"]=="L1" and ident not in seen_banks:
                b=json.loads((folder/(ident+".json")).read_text())
                seen_banks.add(ident)
                wall+=len(spec["seeds"])*b["wall"]
                storage+=len(spec["seeds"])*(b["event_bytes"]+b["array_bytes"])
            wall+=factor*elapsed
            storage+=factor*(r["bytes"]+6000)
        report.update(projected_serial_seconds=wall, projected_disk_gib=storage/2**30,
                      calibrated_cells=len(rows), planned_cells=len(freq))
    save(folder/(name+".json"), report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["check","smoke","calibrate","run","audit"], default="run")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.mode=="check":
        checks()
        return
    smoke = args.mode=="smoke"
    spec = plan(smoke)
    folder = ROOT/"results"/("copy-stage1-"+("smoke-" if smoke else "dev-")+signature(spec))
    folder.mkdir(parents=True, exist_ok=True)
    items = list(jobs(spec))
    if args.mode=="calibrate":
        items = [j for j in items if j["seed"]==spec["seeds"][0] and j["init"]=="random"]
    print(f"{args.mode}: {folder} | {len(items)} fits | 1 CPU worker",flush=True)
    with FileLock(str(folder/"active.lock"),timeout=0), threadpool_limits(1):
        if args.mode=="audit":
            paths = sorted(p for p in folder.glob("*.gz") if p.with_suffix(".json").is_file())
            if not paths:
                raise RuntimeError("No committed ledgers")
            progress=Progress(0,len(paths))
            for p in paths:
                progress.show(p.stem)
                n, counts=audit_read(p)
                rec=json.loads(p.with_suffix(".json").read_text())
                ref=rec.get("target_bill",rec.get("counts"))
                expected=rec["end"]["target"] if "end" in rec else rec["starts"]
                if n!=expected or dict(counts)!=ref:
                    raise AssertionError(p)
                progress.done+=1
            progress.show("audited", final=True)
            return
        save(folder/"protocol.json", dict(**spec, profiles=PROFILES, scoring="four VALID words, eight unseen dev conditions",
                                         torch=torch.__version__,numpy=np.__version__,python=sys.version))
        missing = [j for j in items if not (folder/(key(j)+".json")).is_file()]
        progress = Progress(len(items)-len(missing),len(items))
        try:
            for j in missing:
                progress.show(key(j))
                if shutil.disk_usage(folder).free < 256*2**20:
                    raise OSError("Less than 256 MiB free; completed fits are resumable")
                execute(folder,j,spec,smoke)
                progress.done+=1
            noise={}
            for seed in sorted({j["seed"] for j in items}):
                _, states=controls(seed,spec["pairs"])
                noise[seed]=dict(rmse=scoring_noise(states[spec["pairs"]*2:], seed),
                                 external_source_starts=8*4*1024)
            save(folder/"scoring_noise.json", noise)
            report=summarize(folder,spec,items)
        except BaseException:
            progress.show("interrupted/failed; committed fits retained",final=True)
            raise
        progress.show("complete",final=True)
        print(json.dumps(report, ensure_ascii=False),flush=True)


if __name__=="__main__":
    try:
        main()
    except Timeout:
        sys.exit("This results directory is already in use.")
    except KeyboardInterrupt:
        sys.exit(130)

