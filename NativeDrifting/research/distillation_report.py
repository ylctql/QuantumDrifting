"""Verify NATIVE-008, replay saved student gates, and summarize the development split."""
import argparse
import contextlib
import io
import sys

import numpy as np

import run
sys.path.insert(0, str(run.ROOT/"experiments"))
from distill_circuits import circuit, overlaps, score, teachers


def audit(cell, row, settings):
    seed, n, k = cell["seed"], cell["qubits"], cell["branches"]
    streams = np.random.SeedSequence(seed).spawn(4)
    target, _ = teachers(n, k, settings["teacher_layers"], np.random.default_rng(streams[0]))
    rng = np.random.default_rng(streams[2])
    probes = rng.normal(size=(settings["score_probes"],2**n))+1j*rng.normal(size=(settings["score_probes"],2**n))
    probes /= np.linalg.norm(probes, axis=1, keepdims=True)
    for candidates in row["methods"].values():
        for result in candidates.values():
            gates = np.array(result["student_angles"])
            if gates.shape != (k, (3*n-1)*settings["student_layers"]):
                raise ValueError("Wrong deployed gate count")
            student = np.stack([circuit(a,n) for a in gates])
            np.testing.assert_allclose(np.diag(overlaps(student,student)),1,atol=1e-11)
            point = result["curve"][-1]
            for key,value in score(target,student,probes).items():
                np.testing.assert_allclose(point[key],value,atol=1e-12)
            for p in [*result["curve"], *result["secondary"].values()]:
                b = p["paid"]
                assert b["student_inverse"] == b["teacher_forward"]+b["student_forward"]
                assert b["product_readouts"]+b["bell_readouts"] == b["student_inverse"]
            for axis,p in result["secondary"].items():
                assert p["paid"][axis] <= p["limit"]


def means(points, keys):
    return {key:float(np.mean([p[key] for p in points])) for key in keys}


def summarize(rows, s):
    result = {"split":"development only", "paired_instances":len(rows), "trainings":0,
              "selected_learning_rates":{}, "conditions":{}}
    metrics = ("process_ot","matched_average_gate_infidelity","heldout_haar_infidelity","two_copy_moment_hs2")
    for k, methods in ((1,s["unitary_arms"]), (4,s["ensemble_arms"])):
        pool = [(c,r) for c,r in rows if c["branches"] == k]
        rates = {}
        for arm in methods:
            values = {rate:float(np.mean([r["methods"][arm][str(rate)]["curve"][-1]["process_ot"]
                                         for _,r in pool])) for rate in s["learning_rates"]}
            rates[arm] = min(values, key=values.get)
        result["selected_learning_rates"][str(k)] = rates
        for n in sorted({c["qubits"] for c,_ in pool}):
            part = [r for c,r in pool if c["qubits"] == n]
            block = {"initial":means([r["initial"] for r in part],metrics),
                     "coarse_whitebox":means([r["coarse_whitebox"] for r in part],metrics),
                     "pairs":len(part),"methods":{}}
            for arm in methods:
                fits = [r["methods"][arm][str(rates[arm])] for r in part]
                points = [r["curve"][-1] for r in fits]
                entry = means(points,metrics)
                entry["mean_bill"] = means([p["paid"] for p in points],points[0]["paid"].keys())
                entry["worst_unspent_fraction"] = max(1-p["paid"]["student_inverse"]/p["limit"] for p in points)
                entry["secondary"] = {}
                for axis in ("teacher_forward","logical_cx"):
                    ps = [r["secondary"][axis] for r in fits if axis in r["secondary"]]
                    entry["secondary"][axis] = {"covered":len(ps), "pairs":len(fits)}
                    if len(ps) == len(fits):
                        entry["secondary"][axis].update(means(ps,metrics))
                        entry["secondary"][axis]["mean_actual_cost"] = float(np.mean([p["paid"][axis] for p in ps]))
                block["methods"][arm] = entry
            result["conditions"][f"q{n}-k{k}"] = block
            result["trainings"] += len(part)*len(methods)*len(s["learning_rates"])
    return result


def main():
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        code = run.run(argparse.Namespace(card="NATIVE-008", verify=True, replay=False, confirm=False))
    if code:
        raise ValueError("Development checks failed")
    folder = run.ROOT/output.getvalue().split()[0]
    protocol = run.read(run.ROOT/"research/protocols/NATIVE-008.json")
    rows = []
    for cell in protocol["cells"]:
        row = run.read(folder/("cell-"+cell["id"]+".json"))["body"]["observation"]
        audit(cell, row, protocol["settings"])
        rows.append((cell,row))
    report = summarize(rows,protocol["settings"])
    run.publish(folder/"development-comparison.json",report)
    for name, block in report["conditions"].items():
        print(name,"initial",round(block["initial"]["process_ot"],4),"white-box",round(block["coarse_whitebox"]["process_ot"],4),
              {m:round(p["process_ot"],4) for m,p in block["methods"].items()})
    print(folder/"development-comparison.json")


if __name__ == "__main__":
    main()
