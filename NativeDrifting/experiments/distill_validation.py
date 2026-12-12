"""NATIVE-009: calibrate each arm on independent teachers, then validate only its selected rate."""
import json
import sys

import numpy as np

from distill_cell import evaluate


def study(s, cell):
    n, k = cell["qubits"], cell["branches"]
    key = "unitary_arms" if k == 1 else "ensemble_arms"
    arms = s[key]
    tune_ids, validation_ids = cell["tuning_seeds"], cell["validation_seeds"]
    if set(tune_ids) & set(validation_ids) or not tune_ids or not validation_ids:
        raise ValueError("Expected disjoint nonempty tuning and validation sets")
    def source(seed):
        return {"qubits": n,"branches": k,"seed": seed}
    tuning = {}
    for seed in tune_ids:
        obs = evaluate(s, source(seed))
        tuning[str(seed)] = {m:{rate:{"ot":fit["curve"][-1]["process_ot"],"bill":fit["executed"]}
                                for rate,fit in obs["methods"][m].items()} for m in arms}
    selected = {m:min(s["learning_rates"],key=lambda rate:np.mean(
        [tuning[str(seed)][m][str(rate)]["ot"] for seed in tune_ids])) for m in arms}
    validation = {}
    worst_slack = 0.
    coverage = True
    for seed in validation_ids:
        row = {"methods":{}}
        for m in arms:
            # No alternative rate sees this validation teacher.
            config = dict(s,learning_rates=[selected[m]])
            config[key] = [m]
            obs = evaluate(config,source(seed))
            fit = obs["methods"][m][str(selected[m])]
            row["initial"], row["coarse_whitebox"] = obs["initial"], obs["coarse_whitebox"]
            row["methods"][m] = fit
            point = fit["curve"][-1]
            worst_slack = max(worst_slack, 1-point["paid"]["student_inverse"]/point["limit"])
            coverage &= set(fit["secondary"]) == {"teacher_forward","logical_cx"}
        validation[str(seed)] = row
    bounds = (min(s["learning_rates"]),max(s["learning_rates"]))
    return {"metrics":{"max_primary_unused_fraction":worst_slack,"missing_resource_axis":int(not coverage)},
            "selected_rates":selected,"boundary_rates":[m for m in arms if selected[m] in bounds],
            "tuning":tuning,"validation":validation,
            "single_branch_reduced_qdm_alias":"hst" if k == 1 else None}


if __name__ == "__main__":
    request = json.load(sys.stdin)
    print(json.dumps(study(request["settings"],request["cell"]), allow_nan=False))
