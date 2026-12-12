"""Protocol-external or synthetic checks for NATIVE-023."""
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
from scipy.special import ndtri

import scaling_analysis as ana
from curve_progress import Progress
from scale_chain import Panels, advance, models, paired, rng_for
from shared_circuits import circuits
from shared_training import bell_success, train


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def dense_check(spec):
    root = spec["check_seed"]
    worst = 0.
    checks = 0
    reads = 0
    with Progress("Dense vs transfer", 6) as bar:
        for n in range(2, 8):
            seed = root, n, 0
            rng = rng_for(*seed)
            m = 6*n-2
            q, t = rng.normal(0, .4, (2, m, m))
            for v in (t, q, q+np.eye(m)*np.pi/2, q-np.eye(m)*np.pi/2):
                # Each shifted query also compared with a different source.
                for u in (t, q):
                    exact = bell_success(circuits(v, n), circuits(u, n), False)
                    worst = max(worst, float(np.max(abs(exact-paired(v, u, n)))))
                    checks += m
            if n <= 4:
                teacher, model = models(seed, n)
                panel = Panels(dict(spec, panel=18), seed, n)
                for (a, within, x), s in zip(panel.panels, panel.score(model.weights)):
                    b = x @ model.weights
                    def dist(v, w):
                        f = bell_success(circuits(np.repeat(v, len(w), axis=0), n),
                                         circuits(np.tile(w, (len(v), 1)), n), False)
                        return np.sqrt(1-f).reshape(len(v), len(w))
                    d1, d2 = (dist(v, v)[np.tril_indices(len(v), -1)].mean() for v in (a, b))
                    ref = (2*dist(a, b).mean()-d1-d2)/panel.spread
                    worst = max(worst, abs(float(ref-s)), abs(float(d1-within)))
                class DenseSource:
                    def __init__(self, source):
                        self.source, self.n = source, source.n

                    def draw(self, stream, count):
                        return circuits(self.source.draw(stream, count), self.n)
                for rule in ("qdm", "ot"):
                    cfg = spec["rates"][rule], False, spec["batch"][rule]
                    old, bill, _ = train(DenseSource(teacher), "shared", rule, 4, cfg, seed, (4096,))
                    cap = old[-1]["paid"]["inverse"]
                    reads += bill["inverse"]+2*cap+cap//2
                    a = advance(spec, seed, n, rule, cap)
                    b = advance(spec, seed, n, rule, cap, advance(spec, seed, n, rule, cap//2))
                    require(a == b, "RNG and Adam resume mismatch")
                    require(a["updates"] > 0 and a["updates"] == old[-1]["updates"]
                            and a["weights"] == old[-1]["weights"], f"Adam mismatch {rule}/{n}")
                    require(all(a["paid"][k] == v for k, v in old[-1]["paid"].items()), "Dense meter")
            bar.advance()
    require(worst < 1e-11, "Incorrect overlap or energy formula")
    return dict(max_abs_error=worst, pairs=checks, comparison_reads=reads)


def statistical(spec):
    s = dict(spec, bootstrap=80)
    require(ana.hit([[.09, .11], [.09, .09], [.08, .09]], .10) == 1, "Both panels")
    require(ana.hit([[.08, .09], [.2, .09]], .10) is None, "Two consecutive hits")
    require(ana.median_bin([.4, .09, .51]) is None and ana.median_bin([.4, .1, .5]) == 1,
            "Censoring boundary")
    result = {}
    with Progress("Synthetic scaling", 3) as bar:
        for form, slope in (("power", 1.55), ("exp", .49), ("censored", 0)):
            records = []
            for n in s["fit"]+s["predict"]:
                loc = 16.6+slope*(np.log2(n/2) if form == "power" else n-2)
                for i in range(s["teachers"]):
                    t = loc+.35*ndtri((i+.5)/s["teachers"]) if form != "censored" else 40
                    # t is the second qualified grid point in the artificial trajectory.
                    ix = np.searchsorted(np.log2(s["budgets"][1:]), t)
                    scores = [[.8, .8]]*ix+[[.01, .01]]*2
                    records.append(dict(n=n, qdm=dict(scores=scores[:len(s["budgets"])]),
                                        diag=dict(initial=[1.]*2, oracle=[0.]*2,
                                                  sweep=dict(inverse=1000*(6*n-2)))))
            data = ana.compare(s, records, ana.freeze(s, records))
            result[form] = data["decision"]
            bar.advance()
    require(result == {"power":"moderate-power", "exp":"exponential-favored", "censored":"inconclusive"},
            f"Unexpected synthetic decision {result}")
    return result


def recovery(runner, info, folder):
    io = runner.io
    spec = info["spec"]
    s = dict(spec, fit=[2, 3], predict=[4], teachers=1, seed=spec["check_seed"],
             budgets=[2500, 4100, 8192], epsilon=-100., blocks=2, panel=16, bootstrap=8)
    test = dict(info, spec=s)
    sig = io.digest(io.canonical(test))
    with TemporaryDirectory(dir=folder, prefix="recovery-") as tmp:
        path = Path(tmp)
        key = 2, 0, "qdm"
        runner.task((path, sig, dict(s, budgets=[2500]), key))
        prefix, done = runner.load(path, sig, s, key)
        require(not done and prefix["executed"]["inverse"] == 2500, "Missing prefix")
        full = runner.execute(path, test, 2)
        final, done = runner.load(path, sig, s, key)
        ref = advance(s, (s["seed"], 2, 0), 2, "qdm", 8192)
        require(done and final["path"][0] == prefix["path"][0]
                and all(final[k] == v for k, v in ref.items()), "Partial recovery")
        before = {f: f.stat().st_mtime_ns for f in path.glob("n*.json")}
        got = runner.execute(path, test, 2)
        require(full == got and all(f.stat().st_mtime_ns == old for f, old in before.items()),
                "Recomputed a finished job")
        receipt = runner.receipt(path, key)
        item = io.read(receipt)
        item["body"]["state"]["updates"] += 1
        runner.atomic(receipt, io.canonical(item))
        try:
            runner.load(path, sig, s, key)
        except ValueError:
            pass
        else:
            raise ValueError("Modified receipt passed")
        early = dict(s, epsilon=100.)
        early_key = (3, 1, "ot")
        runner.task((path, sig, early, early_key))
        st, done = runner.load(path, sig, early, early_key)
        require(done and len(st["scores"]) == 2, "Did not stop after second hit")
        return dict(recovery=True, corruption_rejected=True, early_stop=True,
                    training=full["training"]["inverse"], diagnostic=full["diagnostics"]["inverse"])


def run(runner, info, folder):
    spec = info["spec"]
    sig = runner.io.digest(runner.io.canonical(info))
    outcome = dict(signature=sig, dense=dense_check(spec), synthetic=statistical(spec),
                   resume=recovery(runner, info, folder))
    runner.io.publish(folder/f"check-{sig[:16]}-{time.time_ns()}.json", outcome)
    print(outcome)
