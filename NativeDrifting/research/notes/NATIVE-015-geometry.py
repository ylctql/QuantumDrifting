"""Post-hoc, exact-matrix check on saved NATIVE-015 models. No training or teacher calls."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import reupload_pilot as pilot
import numpy as np
from shared_circuits import rng_for
from shared_training import bell_success


def check():
    jobs, manifest = pilot.inputs()
    sig = pilot.io.digest(pilot.io.canonical(manifest))
    folder = pilot.BASE / sig[:16]
    count, error = 0, 0.
    for job in jobs:
        row = pilot.read_job(folder, sig, job)
        n = pilot.CELLS[row["seed"][1]][1]
        theta = np.array(row["curve"][str(pilot.CAPS[-1])]["theta"])
        model = pilot.Reupload(n, theta, pilot.SCALE)
        seed = (150637, *row["seed"])
        x = pilot.SCALE * (2*rng_for(*seed).random((512, 3))[:, :n] - 1)
        u = model.draw(rng_for(*seed), len(x))
        measured = bell_success(u[::2], u[1::2], False)
        h = (x[::2]-x[1::2])/2
        predicted = np.prod((np.cos(h)**2-np.sin(theta[:n])*np.sin(h)**2)**2, axis=1)
        error = max(error, float(np.max(np.abs(measured-predicted))))
        count += len(measured)
    if error > 1e-12:
        raise ValueError(f"Mismatch: {error}")
    print(f"{len(jobs)} models, {count} pairs. Maximum absolute discrepancy {error:.3g}.")


if __name__ == "__main__":
    check()
