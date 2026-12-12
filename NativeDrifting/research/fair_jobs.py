"""Cumulative training, historical input checks and receipt integrity."""
from dataclasses import replace
from importlib.metadata import version
from time import perf_counter

import curve_jobs as cj
from curve_jobs import io
import budget_curves as old
from budget_path import advance as legacy
from fair_training import advance
from shared_circuits import CELLS
import numpy as np
import fair_exchange as exchange

SPEC = "research/protocols/NATIVE-024.json"
FILES = [SPEC, "research/cards/NATIVE-024.md", "research/notes/NATIVE-024-proposal.md",
         "research/notes/NATIVE-024-review.md", "experiments/fair_training.py",
         "research/fair_scores.py", "research/fair_jobs.py", "research/fair_baselines.py",
         "research/fair_checks.py", "experiments/fair_accel.py", "experiments/fair_exchange.py",
         "experiments/scale_chain.py", "research/fair_cuda.py"]
ROOT = io.ROOT/"runs/NATIVE-024"


def source(spec):
    original = io.read(io.ROOT/cj.SPEC)
    info = old.manifest(original, "cuda")
    sig = old.signature(info)
    folder = old.ROOT/spec["source"]
    if sig[:16] != spec["source"] or io.read(folder/"manifest.json") != info:
        raise ValueError("NATIVE-020 software, lock or environment changed")
    if original["seed"] != spec["eval"] or original["panel_id"] != spec["panel_id"]:
        raise ValueError("Cannot pair different teachers or panels")
    jobs = cj.build(original)
    return original, jobs, folder, sig


def manifest(spec):
    _, _, folder, sig = source(spec)
    return dict(source=sig, split=spec["split"], backend="cuda", numba=version("numba"),
                llvmlite=version("llvmlite"), psutil=version("psutil"),
                source_summary=io.digest((folder/"summary.json").read_bytes()),
                spread=io.digest((folder/"spread.json").read_bytes()),
                files={f:io.digest(io.project_file(f).read_bytes()) for f in FILES})


def jobs_for(spec, stage, lock=None):
    _, jobs, _, _ = source(spec)
    test = spec.get("test")
    size = spec["tune_teachers"] if stage == "tune" else spec["teachers"]
    base = spec[test] if test else spec["tune" if stage == "tune" else "eval"]
    out = []
    for j in jobs:
        if (j.instance >= size or j.replica >= (1 if stage=="tune" else spec["replicas"])
                or j.k not in spec["capacities"]):
            continue
        panel = spec.get("test_panel", j.panel)
        if stage == "fork":
            if j.rule == "ot":
                for idx, name in enumerate(spec["forks"]):
                    config = (*j.config, spec["primary"], spec["factor"] if name.endswith("slow") else 1.)
                    out.append(replace(j, stage=stage, rule=name, base=base, panel=panel, config=config,
                                       budgets=(spec["caps"][-1],), saved=j.key))
            continue
        for rule in spec["methods"]:
            if j.rule != ("ot" if rule in ("ot","dot") else "qdm"):
                continue
            options = (range(len(spec["grid"])) if stage=="tune" else
                       [lock["choice"][f"{rule}-{j.cell}-{j.k}"]["candidate"]])
            for c in options:
                rate, decay = spec["grid"][c]
                cfg = (rate, False, spec["batch"], spec["decay_after"], spec["factor"] if decay else 1.)
                reuse = not test and stage == "eval" and rule == j.rule and cfg[:3] == j.config
                caps = (spec["primary"],) if stage == "tune" else tuple(spec["caps"])
                out.append(replace(j, stage=stage, base=base, panel=panel, config=cfg, rule=rule, candidate=c,
                                   budgets=caps, saved=j.key if reuse else ""))
    return sorted(out, key=cost, reverse=True)


def cost(j):
    wt = cj.WEIGHT[j.cell][int(j.rule.startswith(("ot","dot")))]
    return (wt if j.rule != "shadow" else (14 if j.cell == 9 else 3.5))


def historical(folder, sig, key, cap):
    item = io.read(folder/str(cap)/(key+".json"))
    if item["sha256"] != old.signature([sig,key,cap,item["row"]]):
        raise ValueError(f"Invalid source {key}")
    return item["row"]


def point(state, cap, reused=False):
    part = dict(cap=cap, reused=reused)
    for k in ("scores","weights","updates","paid","executed","moments"):
        if k in state:
            part[k] = state[k]
    return part


def train(args):
    j, spec, source_sig = args
    return _train(j,spec,source_sig,None,None)


def batches(missing, spec, source_sig, handles):
    """Two tuning schedules that differ only after the cutoff share their prefix."""
    groups = {}
    for j in missing:
        key = (exchange.key(j),j.rule,j.k,j.config[:4]) if j.stage=="tune" else j.key
        groups.setdefault(key,[]).append(j)
    return [(group,spec,source_sig,handles.get(exchange.key(group[0]))) for group in groups.values()]


def train_group(args):
    group,spec,source_sig,handle = args
    with exchange.view(handle) as cache:
        prefix = None
        first = group[0]
        if len(group)>1 and first.budgets[0]>first.config[-2]:
            prefix = advance(first,first.config[-2],cache=cache)
        return [_train(j,spec,source_sig,prefix,cache) for j in group]


def _train(j,spec,source_sig,prev,cache):
    start = perf_counter()
    teacher, points = None, []
    cutoff = spec["teacher_cap"] if j.stage == "eval" else None
    folder = old.ROOT/spec["source"]
    if j.stage == "fork":
        if spec.get("test"):
            prev = legacy(replace(j, rule="ot", config=j.config[:3]), spec["primary"])
        else:
            prev = historical(folder, source_sig, j.saved, spec["primary"])
    for cap in j.budgets:
        reuse = j.stage == "eval" and j.saved and (j.config[-1] == 1. or cap <= j.config[-2])
        if reuse:
            state = historical(folder, source_sig, j.saved, cap)
            if teacher is None and state["paid"]["teacher"] > cutoff:
                # Replay only a missing passive teacher-budget snapshot, never fit on scores.
                check = advance(j, cap, prev, cutoff,cache=cache)
                if any(check[k] != state[k] for k in ("weights","paid","rng")):
                    raise ValueError("Historical teacher-budget replay mismatch")
                teacher = check["paid_teacher"]
        else:
            state = advance(j, cap, prev, cutoff,cache=cache)
            if state["paid_teacher"] is not None:
                teacher = state["paid_teacher"]
        points.append(point(state, cap, bool(reuse)))
        prev = state
    if j.stage=="eval" and teacher is None and prev["paid"]["teacher"] == cutoff:
        teacher = {k:prev[k] for k in ("weights","paid","updates")}
    return j, dict(points=points, teacher_point=teacher, reused_from=j.saved), perf_counter()-start


def grade(j, row, scorer, norm, spec):
    for p in row["points"] + ([row["teacher_point"]] if row["teacher_point"] else []):
        if "scores" not in p:
            p["scores"] = scorer.score(j, p["weights"], norm)
        if j.rule == "shadow" and j.stage == "eval" and p.get("cap") == spec["primary"]:
            row["extras"] = scorer.extras(j, p, norm)
        p.pop("moments", None)
    return row


def audit(j, row, spec):
    n = CELLS[j.cell][1]
    shadow = j.rule == "shadow"
    if row["reused_from"] != j.saved or [p["cap"] for p in row["points"]] != list(j.budgets):
        raise ValueError("Invalid history or budget grid")
    prev = None
    teacher = row["teacher_point"]
    if teacher and (j.stage != "eval" or teacher["paid"]["teacher"] > spec["teacher_cap"]):
        raise ValueError("Teacher snapshot overspent")
    for p in row["points"]+([teacher] if teacher else []):
        w = np.array(p["weights"])
        if (w.shape != (j.k, 6*n-2) or not np.isfinite(w).all() or p["updates"] < 0
                or len(p["scores"]) != 2 or not np.isfinite(p["scores"]).all()):
            raise ValueError("Invalid state or panels")
        bills = [p["paid"]]
        if "cap" in p:
            bills.append(p["executed"])
            if bills[1]["teacher"]+bills[1]["student"] != p["cap"]:
                raise ValueError("Invalid executed cap")
            if prev and (prev["updates"] > p["updates"] or any(
                    prev["paid"][k] > p["paid"][k] for k in ("teacher","student","rejected","max_replay"))):
                raise ValueError("Nonmonotone trajectory")
            prev = p
            if any(bills[0][k] > bills[1][k] for k in ("teacher","student","rejected","max_replay")):
                raise ValueError("Tail not paid")
            expect = bool(j.stage=="eval" and j.saved and (j.config[-1]==1. or p["cap"]<=j.config[-2]))
            if p["reused"] != expect:
                raise ValueError("Incorrect reuse tag")
        for b in bills:
            total = b["teacher"]+b["student"]
            cx = (16*(n-1), 16*(n-1), 0, 0, 0, 16*(n-1), 16*(n-1), 2, None, None)[j.cell]
            if (min(b["teacher"],b["student"],b["rejected"],b["max_replay"],*b["handles"]) < 0
                    or b["max_replay"] > 128 or b["inverse"] != (0 if shadow else total)
                    or b["bell_cx"] != 2*n*b["inverse"]
                    or b["teacher_cx"] != (None if cx is None else cx*b["teacher"])
                    or b["student_cx"] != 4*(n-1)*(b["student"]+b["inverse"])
                    or (j.rule.startswith("ot") and b["student"])):
                raise ValueError("Unbalanced read or gate counts")
        if shadow and (p["paid"]["teacher"], p["paid"]["student"]) != (144*p["updates"],360*p["updates"]):
            raise ValueError("Invalid shadow accounting")
    if shadow and j.stage=="eval":
        ext = row["extras"]
        if (np.shape(ext["direct_rmse"]) != (2,2) or np.shape(ext["generator_rmse"]) != (2,2)
                or ("physical" in ext) != (j.cell in (4,7))):
            raise ValueError("Missing shadow diagnostics")
    io.canonical(row)


def cached(path, sig, j, spec):
    body = io.read(path)
    row = body["row"]
    if body["sha256"] != old.signature([sig, j.stage, j.key, row]):
        raise ValueError(f"Receipt changed: {path}")
    audit(j, row, spec)
    return row
