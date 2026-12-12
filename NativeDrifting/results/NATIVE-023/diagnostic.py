"""Post hoc score audit. Reuse the 216 fitted/student and held-out teacher panels; no training."""
import os
from pathlib import Path
import sys
import json
import hashlib
from multiprocessing import get_context, TimeoutError

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.optimize import linear_sum_assignment

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path[:0] = [str(ROOT/"research"), str(ROOT/"experiments")]
from curve_progress import Progress
from scale_chain import Panels, teacher_weights, paired, distance
import qdm_scaling as runner

RUN = ROOT/"runs/NATIVE-023/8f53ac05fafcd185"
spec = runner.io.read(RUN/"manifest.json")["spec"]
sig = runner.io.read(RUN/"status.json")["signature"]


def audit(pair):
    n, t = pair
    training = {}
    for name in ("diag", "qdm", "ot"):
        state, ok = runner.load(RUN, sig, spec, (n, t, name))
        if not ok:
            raise ValueError("Incomplete run")
        training[name] = state
    seed = (spec["seed"], n, t)
    ref = (t+1) % spec["teachers"]
    panel = Panels(spec, seed, n)
    row = dict(n=n, t=t, other=ref)
    for key, weights in [("control", teacher_weights((spec["seed"], n, ref), n)),
                         ("self", teacher_weights(seed, n)),
                         ("qdm", np.asarray(training["qdm"]["weights"])),
                         ("ot", np.asarray(training["ot"]["weights"]))]:
        vals = []
        for a, dpp, x in panel.panels:
            b = x @ weights
            f = paired(np.repeat(a, len(b), axis=0), np.tile(b, (len(a), 1)), n).reshape(len(a), len(b))
            ix, jx = linear_sum_assignment(-f)
            dpq = np.sqrt(1-f).mean()
            dqq = distance(b, b, n, True)
            vals.append(dict(score=float((2*dpq-dpp-dqq)/panel.spread),
                             matched=float(f[ix, jx].mean()), dpp=dpp, dqq=dqq, dpq=float(dpq)))
        scores = [v["score"] for v in vals]
        if key != "control":
            expected = training["diag"]["oracle"] if key == "self" else training[key]["scores"][-1]
            if max(abs(v-w) for v, w in zip(scores, expected)) > 1e-10:
                raise ValueError("Independent re-score disagrees")
        row[key] = dict(both=max(scores) <= spec["epsilon"], panels=vals)
        if key in ("qdm", "ot"):
            row[key]["budget"] = training[key]["executed"]["inverse"]
            row[key]["event"] = runner.analysis.hit(training[key]["scores"], spec["epsilon"]) is not None
    return row


def summarize(rows):
    out = {}
    rng = np.random.default_rng(230777)
    for n in spec["fit"]+spec["predict"]:
        block = [r for r in rows if r["n"] == n]
        data = {}
        for key in ("control", "self", "qdm", "ot"):
            vals = [v for r in block for v in r[key]["panels"]]
            data[key] = dict(both=sum(r[key]["both"] for r in block),
                             **{k:float(np.mean([v[k] for v in vals])) for k in vals[0]})
        draws = rng.integers(len(block), size=(10000, len(block)))
        for cap in [1048576, 2097152, 4194304]:
            outcomes = [[int(r[k]["event"] and r[k]["budget"] <= cap) for r in block] for k in ("qdm", "ot")]
            delta = np.subtract(*outcomes)
            data[str(cap)] = dict(counts=[sum(a) for a in outcomes], gap=float(delta.mean()),
                                  ci95=np.percentile(delta[draws].mean(axis=1), [2.5,97.5]).tolist())
        out[str(n)] = data
    return out


if __name__ == "__main__":
    if runner.io.digest(runner.io.canonical(runner.manifest(spec))) != sig:
        raise ValueError("Run the verified version in its original environment")
    jobs = [(n, t) for n in spec["fit"]+spec["predict"] for t in range(spec["teachers"])]
    rows = []
    with Progress("Post hoc panel check", len(jobs)) as bar:
        with get_context("spawn").Pool(8, initializer=runner.init_worker) as pool:
            it = pool.imap_unordered(audit, jobs)
            while len(rows) < len(jobs):
                try:
                    rows.append(it.next(.3))
                    bar.advance()
                except TimeoutError:
                    bar.show()
    rows.sort(key=lambda r:(r["n"], r["t"]))
    table = summarize(rows)
    result = dict(signature=sig, summary_sha256=hashlib.sha256((RUN/"summary.json").read_bytes()).hexdigest(),
                  post_hoc=True, table=table, rows=rows)
    (OUT/"diagnostic.json").write_bytes(runner.io.canonical(result))
    for n, s in table.items():
        print(n, {k:(s[k]["both"], round(s[k]["score"],4), round(s[k]["matched"],4))
                  for k in ("control", "self", "qdm", "ot")}, s["2097152"]["counts"])
