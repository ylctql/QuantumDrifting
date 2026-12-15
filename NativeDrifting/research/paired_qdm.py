"""NATIVE-028 | signed, resumable confirmation of QDM vs exponential-kernel MMD."""
import argparse
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import paired_qdm_jobs as pair
from paired_qdm_jobs import cj, fb, fs, io, old, Progress
from curve_progress import clock
from curve_score import backend
import numpy as np

SPEC = "research/protocols/NATIVE-028.json"
READY = io.ROOT/"research/notes/NATIVE-028-resume.json"
PREVIOUS = "7a7ab6ead41896aa9f02a4c5e9db2cbb54065dc9cbc30724ce6695497f67d114"
PREFIX_DIGEST = "7b330dbc3d3d4025c302a2945f61a723a127e1b22e64038e2bfb3268aabd1495"
PREFIX_SIZE = 320


def plan():
    spec = io.read(io.project_file(SPEC))
    pattern = pair.templates()
    if (spec["split"] != "confirm" or spec["caps"] != pair.CAPS
            or spec["seed"] in (pair.CHECK, pair.TIMING)
            or spec["check"] != pair.CHECK or spec["bench"] != pair.TIMING
            or io.project_file(spec["optimizer_lock"]) != pair.LOCK
            or spec["teachers"] % pair.BLOCK or len(pattern)*spec["teachers"] != spec["paths"]
            or spec["paths"]*spec["caps"][-1] != spec["total_reads"]
            or any(j.panel != spec["panel_sizes"][j.cell] for j in pattern)):
        raise ValueError("Protocol and job definitions disagree")
    files = [SPEC, "research/cards/NATIVE-028.md", "research/paired_qdm_jobs.py",
             "research/paired_qdm.py", "research/paired_qdm_cache.py",
             "research/paired_qdm_bench.py", spec["optimizer_lock"]]
    manifest = dict(split=spec["split"], source=pair.SOURCE, backend="cuda",
                    predecessor=PREVIOUS, prefix_sha256=PREFIX_DIGEST, imported=PREFIX_SIZE,
                    files={f:io.digest(io.project_file(f).read_bytes()) for f in files})
    return spec, pattern, manifest


def all_jobs(spec, pattern):
    jobs = [j for i in range(0, spec["teachers"], pair.BLOCK)
            for j in pair.jobs_for(pattern, spec["seed"], i)]
    if len(jobs) != spec["paths"] or len({j.key for j in jobs}) != len(jobs):
        raise ValueError("Wrong path count or duplicate path")
    return jobs


def receipt_signature(folder, sig, jobs):
    old.denominators(folder, jobs, None)
    return old.signature([sig, io.read(folder/"spread.json")["sha256"]])


def import_prefix(folder, spec, pattern, manifest):
    """Verify the exact interrupted run and rebind its unchanged rows to this runtime."""
    original = pair.ROOT/PREVIOUS[:16]
    previous = io.read(original/"manifest.json")
    if old.signature(previous) != PREVIOUS or previous["source"] != pair.SOURCE:
        raise ValueError("Invalid predecessor")
    for name, digest in previous["files"].items():
        if name in ("research/paired_qdm.py", "research/paired_qdm_jobs.py"):
            name = "research/notes/NATIVE-028-v1/"+Path(name).name
        if io.digest(io.project_file(name).read_bytes()) != digest:
            raise ValueError("Predecessor input changed: "+name)
    jobs = all_jobs(spec, pattern)
    source_sig = receipt_signature(original, PREVIOUS, jobs)
    ordered = sorted(jobs[:PREFIX_SIZE], key=lambda j:j.key)
    rows, hashes = {}, []
    with Progress("Check old receipts", PREFIX_SIZE) as bar:
        for j in ordered:
            path = original/"eval"/(j.key+".json")
            rows[j.key] = pair.load_row(path, source_sig, j, spec)
            hashes.append(io.digest(path.read_bytes()))
            bar.advance()
    if old.signature(hashes) != PREFIX_DIGEST:
        raise ValueError("Predecessor receipts changed")
    (folder/"eval").mkdir(parents=True, exist_ok=True)
    fb.save_json(folder/"manifest.json", manifest, False)
    fb.save_json(folder/"spread.json", io.read(original/"spread.json"), False)
    sig = receipt_signature(folder, old.signature(manifest), jobs)
    with Progress("Import + verify", PREFIX_SIZE) as bar:
        for j in ordered:
            path = folder/"eval"/(j.key+".json")
            row = rows[j.key]
            io.publish(path, dict(row=row, sha256=old.signature([sig, j.stage, j.key, row])))
            if pair.load_row(path, sig, j, spec) != row:
                raise ValueError("Imported trajectory changed: "+j.key)
            bar.advance()
    fb.save_json(folder/"import.json", dict(source=PREVIOUS, source_receipts=PREFIX_DIGEST,
                 receipt_signature=sig, paths=PREFIX_SIZE), False)


class Training(Progress):
    """Only estimate throughput after a complete mix of heavy and light tasks."""
    def advance(self, amount=1, weight=1):
        self.done += amount
        if self.done-self.cached >= 160:
            self.paid = self.done-self.cached
        self.show()


def train(path, sig, spec, jobs, pool, grader, norms, interrupt_at, cache):
    index = {j.key:j for j in jobs}
    if len(index) != len(jobs):
        raise ValueError("Duplicate paths")
    cached = list(path.glob("*.json"))
    done = set()
    if cached:
        with Progress("Resume audit", len(cached)) as bar:
            for p in cached:
                pair.load_row(p, sig, index[p.stem], spec)
                done.add(p.stem)
                bar.advance()
    size = len(jobs)//spec["teachers"]*pair.BLOCK
    with Training("Train + CUDA", len(jobs), len(done), len(jobs)-len(done)) as bar:
        for start in range(0, len(jobs), size):
            todo = [j for j in jobs[start:start+size] if j.key not in done]
            if todo:
                pair.process(path, sig, spec, todo, pool, grader, norms, bar, interrupt_at, cache)


def summarize(folder, sig, receipt_sig, spec, jobs, verify):
    # Bound memory by keeping only scores and resource sums after each block.
    path = folder/"eval"
    if {p.stem for p in path.glob("*.json")} != {j.key for j in jobs}:
        raise ValueError("Missing or unexpected receipts")
    caps = [*spec["caps"], "teacher"]
    shape = (len(fs.CELLS), spec["teachers"], spec["replicas"], len(spec["capacities"]))
    scores = {cap:{m:np.full(shape, np.nan) for m in spec["methods"]} for cap in caps}
    bills = defaultdict(dict)
    with Progress("Verify", len(jobs)) as bar:
        for start in range(0, len(jobs), 160):
            block = jobs[start:start+160]
            rows = {}
            for j in block:
                row = rows[j.key] = pair.load_row(path/(j.key+".json"), receipt_sig, j, spec)
                idx = j.cell, j.instance, j.replica, spec["capacities"].index(j.k)
                for cap, point in zip(caps, [*row["points"], row["teacher_point"]], strict=True):
                    scores[cap][j.rule][idx] = np.mean(point["scores"])
                bar.advance()
            for line in fb.accounting(block, rows, spec):
                total = bills[line["method"], line["cap"]]
                for field, value in line.items():
                    if field in ("method", "cap", "stage"):
                        total[field] = value
                    elif field == "peak":
                        total[field] = max(value, total.get(field, 0))
                    else:
                        total[field] = total.get(field, 0)+value
    table = []
    for cap, groups in scores.items():
        if not all(np.isfinite(x).all() for x in groups.values()):
            raise ValueError("Incomplete teacher pairs")
        table += fs.comparisons(spec, "teacher" if cap == "teacher" else "total",
                                spec["teacher_cap"] if cap == "teacher" else cap, groups, "qdm")
    main = fs.verdict(spec, table, "exp")
    p = main["primary"]
    if -spec["margin"] < p["lower"] and p["upper"] < spec["margin"]:
        main["decision"] = "suite_equivalent"
    cells = {f"{family}-{n}q" for family, n in fs.CELLS}
    df = spec["teachers"]-1
    factor = fs.t.ppf(1-.025/len(cells), df)/fs.t.ppf(.975, df)
    simultaneous = []
    for r in table:
        if (r["group"] in cells and r["method"] == "exp" and r["section"] == "total"
                and r["cap"] == spec["primary"]):
            radius = float(factor*(r["upper"]-r["delta"]))
            simultaneous.append(dict(group=r["group"], delta=r["delta"],
                                     lower=r["delta"]-radius, upper=r["delta"]+radius))
    reads = sum(bills[m, spec["caps"][-1]]["total"] for m in spec["methods"])
    if len(simultaneous) != len(cells) or reads != spec["total_reads"]:
        raise ValueError("Aggregate coverage or resource mismatch")
    main.update(signature=sig, receipt_signature=receipt_sig, split=spec["split"], paths=len(jobs), total_reads=reads,
                teachers_per_cell=spec["teachers"], paired_panel_scores=len(jobs)*len(caps),
                scoring_student_events=sum(r["panel_student_events"] for r in bills.values()))
    fb.save_csv(folder/"comparison.csv", table, verify)
    fb.save_csv(folder/"primary-tasks-simultaneous.csv", simultaneous, verify)
    fb.save_csv(folder/"resources.csv", list(bills.values()), verify)
    fb.save_json(folder/"summary.json", main, verify)
    return main


def execute(folder, spec, pattern, manifest, workers, verify=False, interrupt_at=None):
    sig = old.signature(manifest)
    jobs = all_jobs(spec, pattern)
    if not verify:
        (folder/"eval").mkdir(parents=True, exist_ok=True)
    fb.save_json(folder/"manifest.json", manifest, verify)
    if not verify and not (folder/"summary.json").exists():
        with Progress("CUDA init", 1) as bar:
            grader = fs.Grader(backend("cuda"), spec["panel_id"])
            bar.advance()
        limit = 2048 if spec["split"] == "check" else 131072
        with pair.EventCache(limit) as cache, cj.pool(workers) as pool:
            norms = old.denominators(folder, jobs, pool)
            train(folder/"eval", old.signature([sig, io.read(folder/"spread.json")["sha256"]]),
                  spec, jobs, pool, grader, norms, interrupt_at, cache)
    receipt_sig = receipt_signature(folder, sig, jobs)
    return summarize(folder, sig, receipt_sig, spec, jobs, verify)


def check(spec, pattern):
    short = [replace(j, panel=32, budgets=(2048, 8192)) for j in pattern]
    demo = dict(spec, split="check", seed=pair.CHECK, teachers=2, paths=160, caps=[2048, 8192],
                primary=2048, teacher_cap=512, total_reads=160*8192)
    info = dict(split="check", spec=demo)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        try:
            execute(root, demo, short, info, 4, interrupt_at=3)
        except KeyboardInterrupt:
            receipts = list((root/"eval").glob("*.json"))
            if len(receipts) != 3:
                raise
        else:
            raise ValueError("Interrupt test failed")
        before = [p.stat().st_mtime_ns for p in receipts]
        summary = execute(root, demo, short, info, 4)
        if before != [p.stat().st_mtime_ns for p in receipts]:
            raise ValueError("Resume overwrote a receipt")
        if execute(root, demo, short, info, 4, verify=True) != summary:
            raise ValueError("Repeat verification failed")
        if (summary["total_reads"] != 160*8192 or summary["paths"] != 160
                or summary["scoring_student_events"] != 160*2*32*3):
            raise ValueError("Unexpected scoring or training budget")
        grader = fs.Grader("cuda", spec["panel_id"])
        gap = 0.
        with Progress("Reference", 20) as bar:
            for j in pair.jobs_for(pattern, pair.CHECK, count=1):
                if j.k != 4 or j.replica != 0:
                    continue
                state = pair.fj.advance(j, 8192, teacher_cap=512, fast=False)
                actual = io.read(root/"eval"/(j.key+".json"))["row"]
                for point, ref in ((actual["points"][-1], state), (actual["teacher_point"], state["paid_teacher"])):
                    if any(point[k] != ref[k] for k in ("weights","paid","updates")):
                        raise ValueError("Training mismatch "+j.key)
                if actual["points"][-1]["executed"] != state["executed"]:
                    raise ValueError("Uncommitted tail changed")
                norm = cj.spread(j.base, j.cell, j.instance)
                dense = fs.Panels.score(grader, j, state["weights"], norm)
                fast = grader.score(j, state["weights"], norm)
                np.testing.assert_allclose(dense, fast, rtol=0, atol=1e-10)
                gap = max(gap, float(np.max(np.abs(np.subtract(dense, fast)))))
                bar.advance()
        damaged = io.read(receipts[0])
        damaged["row"]["points"][0]["updates"] += 1
        receipts[0].write_bytes(io.canonical(damaged))
        try:
            execute(root, demo, short, info, 4, verify=True)
        except ValueError as err:
            if "Receipt changed" not in str(err):
                raise
        else:
            raise ValueError("Tampered receipt accepted")
        print(f"OK | 3/160 resumed, totals verified, tamper rejected, 20 references, max gap {gap}")


def main():
    start = monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["plan", "run", "verify", "check", "import-prefix"])
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Validate startup without drawing any teachers")
    args = parser.parse_args()
    if args.dry_run and args.action != "run":
        parser.error("--dry-run applies to run only")
    if args.action == "run" and not args.confirm:
        parser.error("Independent confirmation requires run --confirm")
    spec, pattern, info = plan()
    if args.action == "check":
        return check(spec, pattern)
    sig = old.signature(info)
    folder = pair.ROOT/sig[:16]
    print(f"{spec['paths']:,} paths | {spec['total_reads']:,} simulated reads | {folder}", flush=True)
    if args.action == "plan":
        print(sig)
        return
    ready = io.read(READY)
    if ready["signature"] != sig:
        raise ValueError("Prepared signature differs. Check the protocol and implementation.")
    if args.action == "import-prefix" or (args.action == "run" and not args.dry_run
                                         and not (folder/"import.json").exists()):
        import_prefix(folder, spec, pattern, info)
        if args.action == "import-prefix":
            return
    jobs = all_jobs(spec, pattern)
    fb.save_json(folder/"manifest.json", info, True)
    rsig = receipt_signature(folder, sig, jobs)
    fb.save_json(folder/"import.json", dict(source=PREVIOUS, source_receipts=PREFIX_DIGEST,
                 receipt_signature=rsig, paths=PREFIX_SIZE), True)
    if not all((folder/"eval"/(j.key+".json")).is_file() for j in jobs[:PREFIX_SIZE]):
        raise ValueError("Missing imported receipt. Run import-prefix to restore the original rows.")
    if args.dry_run:
        index = {j.key:j for j in jobs}
        existing = list((folder/"eval").glob("*.json"))
        with Progress("Resume audit", len(existing)) as bar:
            for path in existing:
                pair.load_row(path, rsig, index[path.stem], spec)
                bar.advance()
        print(f"Dry run | {ready['workers']} workers | {backend('cuda')} | {len(existing)} valid receipts")
        return
    summary = execute(folder, spec, pattern, info, ready["workers"], verify=args.action=="verify")
    print("Verified", summary["decision"], summary["primary"], clock(monotonic()-start), flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted. Completed paths retained. Resume with the same command.", flush=True)
        raise SystemExit(130)
