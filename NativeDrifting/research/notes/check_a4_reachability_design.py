"""Offline design check. No teacher construction or fit, no experimental receipt."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
from shared_circuits import features, grid  # noqa: E402


def check(ok, label):
    if not ok:
        raise ValueError(label)


def main():
    plan = json.loads(Path(__file__).with_name("a4_reachability_design.json").read_text(encoding="utf8"))
    old = json.loads((ROOT / "research/protocols/NATIVE-036.json").read_text(encoding="utf8"))
    scope = plan["teacher_access"]
    check(plan["status"] == "design_only" and plan["parent"] == old["card"], "design only")
    check(scope == dict(tune_seed=360214, instances=[0, 1, 2, 3], cell=1,
                        teacher_truth="isolated_static_fit_and_scoring_only"), "teacher allowlist")
    check(scope["tune_seed"] == old["seeds"]["tune"] and old["tune_teachers"] == 4
          and old["teacher"]["cell"] == scope["cell"], "tuning split")
    check(plan["student"] == old["student"], "student")
    seeds = list(plan["root_seeds"].values())
    check(len(set(seeds)) == len(seeds) and not set(seeds).intersection(old["seeds"].values()), "roots")
    check(plan["arms"] == ["grid4", "cube8", "continuous"] and
          plan["transfer_from_selected_grid4"] == ["opposite4", "continuous"], "latent panels")
    score = plan["score"]
    check(score == {key: old["score"][key] for key in (
        "panels", "student_draws", "teacher_exact", "max_S", "min_fidelity", "min_mode_mass")},
        "036 scoring")
    z = np.array([[1, 1, 1], [1, 3, 3], [3, 1, 3], [3, 3, 1]]) / 4
    h, b = features(z, 4), features(1-z, 4)
    for lhs, rhs in [(h, grid(4)), (h.T @ h, np.eye(4)),
                     (b @ h.T, np.ones((4, 4))/2-np.eye(4))]:
        np.testing.assert_allclose(lhs, rhs, atol=1e-14, rtol=0)
    check(np.linalg.matrix_rank(np.vstack((h, b))) == 4, "cube rank")
    locked = len(scope["instances"])*len(plan["arms"])
    check(plan["replicas"] == list(range(4)), "paired starts")
    fits = locked*len(plan["replicas"])
    steps = fits*plan["fit"]["steps"]
    transfer = len(scope["instances"])*len(plan["transfer_from_selected_grid4"])
    batch = plan["fit"]["batch_size"]
    check(batch % 8 == 0, "balanced discrete batches")
    panel = score["panels"]*score["student_draws"]
    totals = dict(fits=fits, steps=steps, optimization_latents=steps*batch,
                  selection=fits, locked=locked, transfer=transfer,
                  scoring_latents=(fits+locked+transfer)*panel)
    check(totals == plan["audit_totals"] and panel*score["min_mode_mass"] == 64, "budget")
    print(json.dumps(dict(status="design_only", teacher_constructions=0, rank_grid=4, rank_cube=4,
                          budget=totals), indent=2))


if __name__ == "__main__":
    main()
