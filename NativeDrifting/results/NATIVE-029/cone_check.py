"""Supplement to 029. Check section 4.2 by enumerating Bell words, without sampling."""
import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path[:0] = [str(ROOT / "research"), str(ROOT / "experiments")]
from run import canonical, digest, read, publish
from distill_circuits import circuit, local_bell
from scale_chain import models
from shared_training import bell_success

PARENT = ROOT / "runs/NATIVE-029/7cb00367675c9b90"


def affected(n, gate):
    layer, k = divmod(gate, 3*n-1)
    left = k % n
    right = left + int(k >= 2*n)
    return list(range(max(0, left-layer), min(n, right+layer+1)))


def check(n, seed):
    source, student = models((seed, n), n)
    rng = np.random.default_rng([seed, n])
    u = student.draw(rng, 1)[0]
    y = circuit(source.draw(rng, 1)[0], n)
    is_identity = np.array(list(product(range(4), repeat=n))) == 0
    # Each column marks the Bell words with success at that specific site.
    err = excluded = 0.
    skipped = 0
    for j, shift in enumerate(np.eye(len(u)) * (np.pi/2)):
        q = np.stack([circuit(u+shift, n), circuit(u-shift, n)])
        exact = bell_success(q, np.stack([y, y]), True)
        site = local_bell(q.conj().transpose(0, 2, 1) @ y, n) @ is_identity
        delta = site[0] - site[1]
        keep = affected(n, j)
        other = np.delete(delta, keep)
        skipped += len(other)
        excluded = max(excluded, np.max(abs(other), initial=0.))
        err = max(err, abs(delta[keep].mean()*len(keep)/n - (exact[0]-exact[1])))
    return dict(width=n, gates=len(u), excluded_pairs=skipped,
                excluded_max=float(excluded), estimator_error=float(err))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    manifest = read(PARENT / "manifest.json")
    sig = digest(canonical(manifest))
    summary = read(PARENT / "summary.json")
    if not summary["passed"] or summary["signature"] != sig or any(
        digest((ROOT / p).read_bytes()) != value for p, value in manifest["files"].items()
    ):
        raise ValueError("Changed development inputs")
    spec = read(ROOT / "research/protocols/NATIVE-029.json")
    cfg = spec["settings"]
    rows = [check(n, cfg["seed"]) for n in cfg["widths"]]
    tol = spec["bounds"]["max_identity_error"][1]
    if max(max(r["estimator_error"], r["excluded_max"]) for r in rows) > tol:
        raise ValueError("Cone identity failed")
    body = dict(parent=sig, supplement_sha256=digest(Path(__file__).read_bytes()),
                split="algebra_supplement", training_reads=0, results=rows)
    out = OUT / "cone_check.json"
    if not args.verify:
        publish(out, body)
    if canonical(body) != canonical(read(out)):
        raise ValueError("Inconsistent replay")
    print(rows)


if __name__ == "__main__":
    main()
