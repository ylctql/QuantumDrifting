"""Extend selected development trajectories on the same teachers with nested paired restarts."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

from distill_cell import train
from distill_circuits import circuit, score, teachers

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8-sig"))


def trajectory(job):
    n, k, teacher, restart, s, rates = job
    streams = np.random.SeedSequence(teacher).spawn(4)
    target, _ = teachers(n, k, s["teacher_layers"], np.random.default_rng(streams[0]))
    rng = np.random.default_rng(streams[2])
    shape = (s["score_probes"], 2**n)
    probes = rng.normal(size=shape) + 1j*rng.normal(size=shape)
    probes /= np.linalg.norm(probes, axis=1, keepdims=True)
    init, training = (streams[1], streams[3]) if restart == 0 else np.random.SeedSequence(
        [10, teacher, restart]).spawn(2)
    start = np.random.default_rng(init).normal(0, .15, (k, s["student_layers"]*(3*n-1)))
    common_seed = int(training.generate_state(1)[0])
    methods = {}
    for method, rate in rates.items():
        fit = train(method, target, start, probes, n, common_seed, rate, s)
        student = np.stack([circuit(a, n) for a in fit["student_angles"]])
        for key, value in score(target, student, probes).items():
            np.testing.assert_allclose(fit["curve"][-1][key], value, rtol=0, atol=1e-12)
        methods[method] = fit
    return str(teacher), str(restart), methods


def study(settings, condition):
    parent = read(settings["source_protocol"])
    cell = next(c for c in parent["cells"] if c["id"] == condition["id"])
    obs = read(settings["source_directory"]+"/cell-"+cell["id"]+".json")["body"]["observation"]
    rates = obs["selected_rates"]
    s = dict(parent["settings"], readout_budgets=settings["readout_budgets"])
    jobs = [(cell["qubits"], cell["branches"], teacher, restart, s, rates)
            for teacher in cell["validation_seeds"] for restart in range(settings["restarts"])]
    traces = {}
    checked = 0
    with ProcessPoolExecutor(max_workers=min(settings["workers"], len(jobs))) as pool:
        for teacher, restart, methods in pool.map(trajectory, jobs):
            traces.setdefault(teacher, {})[restart] = methods
            if restart == "0":
                for name, fit in methods.items():
                    original = obs["validation"][teacher]["methods"][name]["curve"]
                    previous = {p["limit"]: p for p in fit["curve"]}
                    if any(previous[p["limit"]] != p for p in original):
                        raise ValueError(f"Trajectory prefix differs: {teacher} {name}")
                    checked += len(original)
    expected = len(cell["validation_seeds"])*len(rates)*len(parent["settings"]["readout_budgets"])
    if checked != expected:
        raise ValueError("Incomplete prefix replay")
    return {"metrics":{"missing_prefix_points":expected-checked}, "prefix_points":checked,
            "selected_rates":rates, "traces":traces}


if __name__ == "__main__":
    request = json.load(sys.stdin)
    print(json.dumps(study(request["settings"], request["cell"]), allow_nan=False))
