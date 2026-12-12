"""Compare archived NATIVE-014 scores under a shared total-readout ceiling."""
import sys
import time

import shared_comparison as study
import numpy as np
from scipy.stats import t

io = study.io
ROOT = io.ROOT / "runs/NATIVE-014/ead2a983c885ac2b"
ARMS = (("branch", "qdm"), ("shared", "qdm"), ("branch", "ot"), ("shared", "ot"))
FAMILIES = [f for f, _ in study.CELLS]
WEIGHTS = np.array([1 / (len(set(FAMILIES)) * FAMILIES.count(f)) for f in FAMILIES])


def read_calibration():
    manifest = io.read(ROOT / "manifest.json")
    sig = io.digest(io.canonical(manifest))
    if sig[:16] != ROOT.name or manifest != study.manifest():
        raise ValueError("Unexpected NATIVE-014 source or runtime signature")
    lock = io.read(ROOT / "configuration-lock.json")
    spec = io.read(io.ROOT / study.SPEC)
    jobs = study.build_jobs(spec, "variance", spec["variance_teachers"], spec["variance_replicas"], lock)
    vsig = io.digest(io.canonical([sig, lock]))
    shape = (len(study.CELLS), spec["variance_teachers"], spec["variance_replicas"],
             len(spec["capacities"]), len(ARMS), len(spec["budgets"]), 7)
    data = np.full(shape, np.nan)
    start = last = time.monotonic()
    tty = sys.stderr.isatty()
    done = 0

    def progress(label, final=False):
        elapsed = time.monotonic() - start
        eta = f" ETA {elapsed * (len(jobs)-done) / done:.0f}s" if done and not final else ""
        line = f"{label} {done}/{len(jobs)} elapsed {elapsed:.1f}s{eta}"
        print(("\r" + line.ljust(90)) if tty else line, file=sys.stderr,
              end="\n" if final or not tty else "", flush=True)

    progress("Checking calibration")
    try:
        for j in jobs:
            body = study.read_receipt(ROOT / "variance" / (j.key + ".json"), vsig, j)
            if tuple(body["config"]) != j.config:
                raise ValueError(f"Configuration mismatch for {j.key}")
            index = (j.cell, j.instance, j.replica, spec["capacities"].index(j.k), ARMS.index((j.arch, j.rule)))
            for i, point in enumerate(body["curve"]):
                bill = point["paid"]
                scores = point["scores"]
                total = bill["teacher"] + bill["student"]
                if total != bill["inverse"]:
                    raise ValueError("Bell readout accounting mismatch")
                data[index + (i,)] = [total, bill["teacher"], bill["student"],
                                      *[np.mean([s[m] for s in scores]) for m in ("energy", "ot", "moment2_hs")],
                                      np.mean([s["replay_rmse"][0] for s in scores])]
            done += 1
            if time.monotonic() - last > (.75 if tty else 30):
                progress("Checking calibration")
                last = time.monotonic()
        if not np.isfinite(data).all() or (np.diff(data[..., 0], axis=-1) <= 0).any():
            raise ValueError("Incomplete or unordered archive")
    except BaseException:
        progress("Interrupted or failed", True)
        raise
    progress("Verified", True)
    return data


def last_saved(data, cap):
    # Choose by the bill alone. Never peek at the error or drop an over-budget run.
    idx = (data[..., 0] <= cap).sum(axis=-1) - 1
    if idx.min() < 0:
        raise ValueError("Ceiling precedes an arm's earliest checkpoint")
    chosen = np.take_along_axis(data, idx[..., None, None], axis=-2).squeeze(-2)
    return chosen, idx


def interpolate(data, target):
    lower, idx = last_saved(data, target)
    if (data[..., -1, 0] < target).any():
        raise ValueError("No extrapolation beyond the common support")
    next_idx = np.minimum(idx+1, data.shape[-2]-1)
    upper = np.take_along_axis(data, next_idx[..., None, None], axis=-2).squeeze(-2)
    width = upper[..., 0] - lower[..., 0]
    fraction = np.divide(target-lower[..., 0], width, out=np.zeros_like(width), where=width>0)
    return lower + fraction[..., None]*(upper-lower)


def suite(values):
    return np.tensordot(WEIGHTS, values, axes=(0, 0))


def summarize(label, chosen):
    # Pair before averaging across teachers. Each of the six families has equal weight.
    teachers = chosen.mean(axis=(2, 3))
    per_cell = teachers.mean(axis=1)
    main = teachers[..., 3]
    differences = main[..., :2] - main[..., 2:]
    se = np.sqrt((WEIGHTS**2) @ (differences.var(axis=1, ddof=1)/main.shape[1]))
    delta = suite(differences.mean(axis=1))
    # Exploratory simultaneous intervals for the two architectures at two ceilings.
    margin = t.ppf(1-.05/(2*4), main.shape[1]-1) * se
    print(label, "columns: branch QDM, shared QDM, branch OT, shared OT")
    print("total, teacher, student, energy, assignment, moment 2, replay")
    print(suite(per_cell).T)
    print("K=4,8", suite(chosen[..., 3].mean(axis=(1, 2))))
    print("paired QDM-OT, lower, upper", np.stack([delta, delta-margin, delta+margin]))
    print("QDM lower, count per architecture", (differences < 0).sum(axis=(0, 1)))
    paired = differences[:, :, 1]
    hw = t.ppf(1-.05/(2*len(paired)), paired.shape[1]-1)*paired.std(axis=1, ddof=1)/np.sqrt(paired.shape[1])
    print("Shared QDM-OT by cell, lower, upper", np.stack([paired.mean(axis=1),
          paired.mean(axis=1)-hw, paired.mean(axis=1)+hw], axis=1))
    print("cell energy", per_cell[:, :, 3])
    print("cell readouts", per_cell[:, :, 0])


def main():
    data = read_calibration()
    np.set_printoptions(precision=7, suppress=True, linewidth=140)
    print("Original endpoint averages", suite(data[..., -1, 3].mean(axis=(1, 2, 3))))
    for cap in (131072, 262144):
        chosen, index = last_saved(data, cap)
        print("Checkpoint counts by arm", np.stack([(index == b).sum(axis=(0, 1, 2, 3)) for b in range(4)]))
        summarize(f"Recorded, ceiling {cap}", chosen)
    for target in (131072, int(data[..., -1, 0].min())):
        estimated = interpolate(data, target)
        np.testing.assert_allclose(estimated[..., 0], target)
        print("Linear sensitivity at", target, "energy only")
        print("by cell", estimated[..., 3].mean(axis=(1, 2, 3)))
        print("suite", suite(estimated[..., 3].mean(axis=(1, 2, 3))))


if __name__ == "__main__":
    main()
