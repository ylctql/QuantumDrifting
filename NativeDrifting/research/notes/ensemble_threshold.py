"""Read-only diagnostic on completed 024 development runs. No tuning/eval seeds of 036."""
from pathlib import Path
import os
import sys
import hashlib
import json

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "experiments"))
from shared_circuits import circuits, features, rng_for
from shared_scoring import fidelity, teacher_for


def signature(x):
    return hashlib.sha256(json.dumps(x, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()).hexdigest()


if __name__ == "__main__":
    folder = root / "runs/NATIVE-024/e0fb1eb7a2b00a48"
    sig = signature(json.loads((folder / "manifest.json").read_bytes()))
    if not sig.startswith(folder.name):
        raise ValueError("024 source mismatch")
    sig = signature([sig, json.loads((folder / "lock.json").read_bytes())])
    for method in ("qdm", "exp", "ot", "dot"):
        rows = []
        for path in sorted((folder / "eval").glob(f"c1-t*-r*-k4-shared-{method}-*.json")):
            receipt = json.loads(path.read_bytes())
            if signature([sig, "eval", path.stem, receipt["row"]]) != receipt["sha256"]:
                raise ValueError(path)
            _, t, r, *_ = path.stem.split("-")
            tid, rep = int(t[1:]), int(r[1:])
            target = teacher_for(200333, 1, tid).bank
            point = receipt["row"]["points"][-1]
            if point["cap"] != 524288:
                raise ValueError("024 endpoint")
            design = features(rng_for(360919, tid, rep).random((1024, 3)), 4)
            cross = fidelity(target, circuits(design @ point["weights"], 3))
            ids = cross.argmax(axis=0)[cross.max(axis=0) >= .5]
            minimum = np.bincount(ids, minlength=4).min()
            rows.append((float(np.mean(point["scores"])), int(minimum)))
        if len(rows) != 16:
            raise ValueError("missing paths")
        print(method, "S 联合 (S≤0.35 / 0.32 / 0.30 / 0.28)",
              [(sum(s <= cut for s, _ in rows), sum(s <= cut and k >= 64 for s, k in rows))
               for cut in (.35, .32, .30, .28)], "最弱支计数", sorted(k for _, k in rows))
