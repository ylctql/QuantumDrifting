"""Small independent numerical and recovery tests. No NATIVE-020 production seeds."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import curve_jobs as cj
from curve_jobs import io, old
import numpy as np
from budget_path import advance
from curve_progress import Progress
from curve_score import Panels, plateau
from shared_scoring import score_point, spread


def stop_check(spec):
    def sim(mutator=None):
        timeline = []
        for budget in spec["budgets"]:
            pair = dict(qdm=.2, ot=.22, gap=-.02)
            row = dict(cap=budget, suite=pair.copy(), capacity={"4":pair.copy(), "8":pair.copy()},
                       cells={"a":pair.copy(), "b":pair.copy()})
            if mutator and budget == 786432:
                group, name, item, amount = mutator
                entry = row[group][name] if name else row[group]
                entry[item] += amount
            timeline.append(row)
            row["plateau"] = plateau(timeline, spec["stop"])
            if row["plateau"]["stop"]:
                return budget
    assert sim() == 786432
    for case in [("suite", None, "ot", -.006), ("suite", None, "qdm", .006),
                 ("suite", None, "gap", .006), ("capacity", "4", "ot", -.011),
                 ("cells", "a", "qdm", -.026)]:
        assert sim(case) != 786432


def path_checks(spec):
    jobs = cj.build(dict(spec, teachers=1, replicas=1), test=True)
    with Progress("Path equivalence", len(jobs)) as bar:
        for j in jobs:
            seed = (j.base, j.cell, j.instance, j.replica)
            t = old.teacher_for(*seed[:3])
            curve, bill, _ = old.train(t, j.arch, j.rule, j.k, j.config, seed, (4096,))
            cap = bill["inverse"]
            direct = advance(j, cap)
            split = advance(j, cap, advance(j, 2048))
            if direct != split:
                raise ValueError(f"Resume mismatch {j.key}")
            if (direct["weights"] != curve[-1]["weights"] or direct["updates"] != curve[-1]["updates"]
                    or any(direct["paid"][k] != v for k, v in curve[-1]["paid"].items())
                    or any(direct["executed"][k] != v for k, v in bill.items())):
                raise ValueError(f"Reference mismatch {j.key}")
            bar.advance()
    return jobs


def panel_checks(jobs, mode, spec):
    scorer = Panels(mode, spec["panel_id"])
    worst = 0
    with Progress("Energy vs reference", len(old.CELLS)) as bar:
        for j in jobs:
            if j.k != 8 or j.rule != "qdm":
                continue
            j = replace(j, panel=64)
            ids = (j.base, j.cell, j.instance)
            weights = np.random.default_rng(j.cell).normal(size=(j.k, 2*(3*old.CELLS[j.cell][1]-1)))
            ref = score_point(*ids, j.replica, j.arch, weights, spec["panel_id"], j.panel)
            got = scorer.score(j, weights, spread(*ids))
            worst = max(worst, float(np.max(np.abs(np.array(got)-[r["energy"] for r in ref]))))
            bar.advance()
        if worst > 1e-7:
            raise ValueError("Energy reference mismatch")
        bar.show(f"max abs err={worst:.2e}")


def recovery(spec, mode, workers):
    import budget_curves as bc
    small = dict(spec, teachers=2, replicas=1, budgets=[2048, 3072, 4096])
    jobs = [replace(j, panel=64) for j in cj.build(small, test=True)]
    info = dict(backend=mode, split="test", spec=small)
    with TemporaryDirectory(dir=io.ROOT/"runs", prefix="test-curves-") as tmp:
        folder = Path(tmp)
        try:
            bc.run(folder, info, small, jobs, workers, interrupt_at=(3072, 17))
        except KeyboardInterrupt:
            if not (folder/"status.json").is_file() or io.read(folder/"status.json")["state"] != "interrupted":
                raise
        else:
            raise RuntimeError("Fault injection did not interrupt")
        files = list((folder/"3072").glob("*.json"))
        assert len(files) == 17
        before = {f:f.stat().st_mtime_ns for f in files}
        bc.run(folder, info, small, jobs, workers)
        assert all(f.stat().st_mtime_ns == stamp for f, stamp in before.items())
        assert io.read(folder/"status.json")["verified"] is True
        for name in ("curves.png", "tasks.png", "curves.csv"):
            assert (folder/name).stat().st_size > 1000
        # A damaged receipt must never be accepted as an existing path.
        bad = io.read(files[0])
        bad["row"]["scores"][0] += .1
        files[0].write_bytes(io.canonical(bad))
        try:
            bc.read_stage(files[0].parent, bc.signature(info), {j.key:j for j in jobs}, 3072, {})
        except ValueError as exc:
            assert "Receipt mismatch" in str(exc)
        else:
            raise RuntimeError("Tampered receipt accepted")


def checks(spec, mode, workers):
    stop_check(spec)
    jobs = path_checks(spec)
    panel_checks(jobs, mode, spec)
    recovery(spec, mode, workers)
    print("PASS | reference, replay, paired scores, plateau, Ctrl+C recovery, tamper detection, plots", flush=True)
