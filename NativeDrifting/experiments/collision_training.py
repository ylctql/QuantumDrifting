"""One paired development source, three finite-copy optimizers, independent scoring."""
import json
import sys

import numpy as np

from collision_sampling import Bill, GroupedSource, collide, gradient_readout, initial_system


METHODS = ("serial", "single", "direct")


def calibration(settings):
    # Public synthetic calibrator only. Compute the exact sequential derivative at
    # this point, including finite-angle effects, using linearity in fresh anchors.
    delta = settings["calibration_offset"]
    system = initial_system(1)
    means = []
    for orientation, side in ((delta, 1), (0, -1)):
        a = orientation + np.arange(3) * (2*np.pi/3)
        weights = np.exp(settings["bandwidth"] * (np.cos(a) - 1) / 2)
        anchor = np.average(np.stack((np.cos(a), np.sin(a)), axis=1), axis=0, weights=weights)
        means.append(anchor[1])
        for phase in (-1, 1):
            system = collide(system, anchor[None, :], phase, -side * phase * settings["serial_angle"])
    direct = (means[0] - means[1]) / 2
    return {"serial": float(direct / (system[0, 1] / 2)),
            "single": float(4 / np.sin(2*settings["single_angle"])), "direct": 1.0}


def accounts(method, shots, p_bill, q_bill):
    p = p_bill.counts()
    q = q_bill.counts()
    anchors = p["anchors"] + q["anchors"]
    swaps = 0 if method == "direct" else anchors
    return {"P": p, "Q": q, "system_preps": 0 if method == "direct" else shots,
            "partial_swaps": swaps, "phase_forward": swaps, "phase_inverse": swaps,
            "readout_inverses": shots, "training_readouts": shots}


def check_accounts(method, bill):
    shots = bill["training_readouts"]
    p, q = bill["P"], bill["Q"]
    target_anchors = 4 * shots if method == "serial" else shots
    return (p["anchors"] + q["anchors"] == target_anchors
            and (method != "serial" or p["anchors"] == q["anchors"] == 2*shots)
            and all(b["candidates"] == b["anchors"] + b["rejected"]
                    and b["copies"] == b["screen_inverses"] + b["anchors"] for b in (p, q)))


def train(method, initial, target, target_scores, settings, gain, training_rng, scoring_rng):
    theta = initial
    p_bill, q_bill = Bill(), Bill()
    curve = []
    shots = settings["shots"]
    for step in range(settings["steps"] + 1):
        model = GroupedSource(theta, 3)
        if step % settings["score_every"] == 0 or step == settings["steps"]:
            measured = model.third_readout(settings["axes"], settings["score_triples_per_axis"], scoring_rng)
            rmse = float(np.sqrt(np.mean((np.array(measured) - target_scores)**2)))
            curve.append({"step": step, "theta": theta, "score": measured, "rmse": rmse,
                          "train": accounts(method, step*shots, p_bill, q_bill)})
        if step < settings["steps"]:
            # Draw independent latent queries and references from the frozen generator.
            queries = model.events(training_rng, shots)
            gradient = gradient_readout(method, queries, target, model, training_rng, settings, p_bill, q_bill)
            theta += settings["learning_rate"] * gain * gradient
    return curve


def evaluate(settings, cell):
    streams = np.random.SeedSequence(cell["seed"]).spawn(8)
    rng = np.random.default_rng(streams[0])
    initial = float(rng.uniform(-np.pi, np.pi))
    offset = float(rng.choice([-1, 1]) * rng.uniform(*settings["initial_offset_range"]))
    target = GroupedSource(initial + offset, 3)
    target_scores = np.array(target.third_readout(settings["axes"], settings["score_triples_per_axis"],
                                                 np.random.default_rng(streams[1])))
    gains = calibration(settings)
    curves = {}
    for i, method in enumerate(METHODS):
        curves[method] = train(method, initial, target, target_scores, settings, gains[method],
                               np.random.default_rng(streams[2+2*i]), np.random.default_rng(streams[3+2*i]))
    valid = all(check_accounts(m, point["train"]) for m in METHODS for point in curves[m])
    score_copies = 3 * len(settings["axes"]) * settings["score_triples_per_axis"]
    return {"metrics": {"accounting_error": int(not valid)}, "initial": initial,
            "target_angle_for_audit_only": initial + offset, "target_score": target_scores.tolist(),
            "target_score_copies_shared": score_copies,
            "model_score_copies_per_arm": score_copies * len(curves["direct"]),
            "gain": gains, "curves": curves}


if __name__ == "__main__":
    request = json.load(sys.stdin)
    print(json.dumps(evaluate(request["settings"], request["cell"]), allow_nan=False))
