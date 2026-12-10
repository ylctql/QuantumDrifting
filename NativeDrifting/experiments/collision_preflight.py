"""NATIVE-002: one replayable stream of finite-copy Z measurements."""
import json
import sys

import numpy as np

from collision_sampling import Bill, GroupedSource, serial_teacher, signs
from register_step import register_step, scenario, tilted_mean


def evaluate(settings, cell):
    angle = np.pi / 3
    n = settings["outputs"]
    bandwidth = settings["bandwidth"]
    step = settings["step"]
    p_bill, q_bill = Bill(), Bill()
    rng = np.random.default_rng(cell["seed"])
    query = np.full(n, angle)
    # Split the registered total equally among independent recoverable streams.
    budget = [settings["stream_copy_cap"]]
    state = serial_teacher(query, GroupedSource(0, 2, budget), GroupedSource(angle, 2, budget),
                           rng, bandwidth, step * bandwidth / 2, p_bill, q_bill)
    z = signs(np.cos(angle)*state[:, 0] - np.sin(angle)*state[:, 1], rng)
    x, p, q = scenario({"id": "rotated"})
    exact_p, hp = tilted_mean(x, p, bandwidth)
    exact_q, hq = tilted_mean(x, q, bandwidth)
    exact = register_step(x, exact_p, exact_q, bandwidth, step)
    bills = [p_bill.counts(), q_bill.counts()]
    valid = (sum(b["copies"] for b in bills) == settings["stream_copy_cap"] - budget[0]
             and all(b["anchors"] == 2*n and b["copies"] == b["screen_inverses"] + 2*n for b in bills))
    return {"metrics": {"accounting_error": int(not valid)}, "z": z.tolist(),
            "oracle_z": float((exact[0, 0] - exact[1, 1]).real), "frozen_z": float(np.cos(angle)),
            "expected_copies_per_output": [2*(1+bandwidth/h) for h in (hp, hq)],
            "P": bills[0], "Q": bills[1], "system_preps": n, "swaps": 4*n,
            "phase_forward": 4*n, "phase_inverse": 4*n, "z_readouts": n}


if __name__ == "__main__":
    request = json.load(sys.stdin)
    print(json.dumps(evaluate(request["settings"], request["cell"]), allow_nan=False))
