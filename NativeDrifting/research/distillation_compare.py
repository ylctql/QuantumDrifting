"""Run/resume the calibration and validation phase, verify receipts and tabulate validation only."""
import argparse
import contextlib
import io
import sys

import numpy as np

import run
from distillation_report import audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run","verify"), default="run", nargs="?")
    args = parser.parse_args()
    card = "NATIVE-009"
    protocol = run.read(run.ROOT/f"research/protocols/{card}.json")
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        status = run.run(argparse.Namespace(card=card,verify=args.action=="verify",replay=False,confirm=False))
    folder = run.ROOT/output.getvalue().split()[0]
    report = {}
    for cell in protocol["cells"]:
        body = run.read(folder/("cell-"+cell["id"]+".json"))["body"]
        obs = body["observation"]
        condition = {"validation_teachers":len(cell["validation_seeds"]),"selected_rates":obs["selected_rates"],
                     "boundary_rates":obs["boundary_rates"],"budget_checks_passed":body["passed"],
                     "metrics":obs["metrics"],"methods":{},"reduced_qdm_alias":obs["single_branch_reduced_qdm_alias"]}
        for seed in cell["validation_seeds"]:
            row = obs["validation"][str(seed)]
            fits = {m:{str(obs["selected_rates"][m]):fit} for m,fit in row["methods"].items()}
            audit(dict(cell,seed=seed), {"methods":fits}, protocol["settings"])
        rows = list(obs["validation"].values())
        condition["coarse_whitebox_ot"] = float(np.mean([r["coarse_whitebox"]["process_ot"] for r in rows]))
        condition["initial_ot"] = float(np.mean([r["initial"]["process_ot"] for r in rows]))
        for m in obs["selected_rates"]:
            fits = [r["methods"][m] for r in rows]
            def average(points):
                return {key:float(np.mean([p[key] for p in points])) for key in
                        ("process_ot","heldout_haar_infidelity","two_copy_moment_hs2")}
            point = average([f["curve"][-1] for f in fits])
            point["resources"] = {k:float(np.mean([f["curve"][-1]["paid"][k] for f in fits]))
                                  for k in fits[0]["curve"][-1]["paid"]}
            for a in ("teacher_forward","logical_cx"):
                ps = [f["secondary"][a] for f in fits if a in f["secondary"]]
                point[a] = dict(covered=len(ps), **(average(ps) if len(ps)==len(fits) else {}))
            condition["methods"][m] = point
        report[cell["id"]] = condition
        print(cell["id"],{m:round(p["process_ot"],4) for m,p in condition["methods"].items()},
              "boundary rates:",condition["boundary_rates"],"budget checks:",body["passed"])
    dest = folder/"validation-comparison.json"
    if args.action == "run":
        run.publish(dest,report)
    elif run.read(dest) != report:
        raise ValueError("Validation report differs from the receipts")
    print(dest)
    return status


if __name__ == "__main__":
    sys.exit(main())
