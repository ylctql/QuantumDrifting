"""Full-budget boundary and file checks, using only NATIVE-036 check seeds."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ensemble_distillation as run
from fair_training import advance


def main():
    cfg, info = run.inputs()
    timing = run.ROOT/"timing"/run.digest(info)[:16]
    record = run.read(timing/"selection.json")
    assert record["inputs"] == info and record["sha256"] == run.digest(record["evidence"])
    choice = record["evidence"]["choice"]
    seed = cfg["seeds"]["check"] + 20
    schedule = [run.Job("check", seed, 0, 0, m, 3) for m in cfg["methods"]]
    checks = []
    with TemporaryDirectory(dir=timing) as tmp, run.Progress("Full checks", len(schedule)) as bar:
        with run.start_pool(min(len(schedule), choice["workers"]), cfg["timeout_s"], bar) as pool:
            paths, _ = run.stage(Path(tmp), "test", schedule, cfg, pool, choice["backend"] == "cuda", monitor=bar)
        restored, _ = run.stage(Path(tmp), "test", schedule, cfg, None, False, verify=True, monitor=bar)
        run.require(restored == paths, "Full restore failed")
    with run.Progress("Full replay",len(schedule)) as bar:
        for j, row in zip(schedule, paths, strict=True):
            old = SimpleNamespace(base=seed, cell=1, instance=0, replica=0, k=4,
                                  config=(.15, False, 8, 65536, .25), rule=j.method)
            last = row["points"][-1]
            bill = last["bill"]
            ref = advance(old, bill["bell"])
            run.np.testing.assert_array_equal(ref["weights"], last["weights"])
            run.require(ref["updates"] == last["updates"], "Full update mismatch")
            for key in ("teacher", "student", "inverse", "teacher_cx", "student_cx", "bell_cx"):
                run.require(bill[key] == ref["executed"][key], "Replay cost mismatch")
            checks.append(dict(method=j.method, snapshots=len(row["points"]), reads=bill["bell"],
                               teacher=bill["teacher"], exact_weights=True, updates=last["updates"]))
            bar.advance()
    run.publish(timing/"full_check.json",dict(test_seed=seed, checks=checks, inputs=run.digest(info)))
    print(checks)


if __name__ == "__main__":
    main()
