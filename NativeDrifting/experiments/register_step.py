"""Evaluate one exact two-register channel on a frozen pure-state query (NumPy)."""
import json
import sys

import numpy as np


def projector(vector):
    vector = np.asarray(vector, dtype=complex)
    vector = vector / np.linalg.norm(vector)
    return np.outer(vector, vector.conj())


def scenario(cell):
    case = cell["id"]
    if case == "complex":
        rng = np.random.default_rng(cell["seed"])

        def random_state():
            return projector(rng.normal(size=4) + 1j * rng.normal(size=4))

        query = random_state()
        return query, [random_state() for _ in range(7)], [query] + [random_state() for _ in range(8)]

    angles = {"rotated": np.pi / 3, "matched": 0.0, "unbiased": np.pi / 2}
    theta = angles[case]

    def basis(angle):
        return [projector([np.cos(a / 2), np.sin(a / 2)]) for a in (angle, angle + np.pi)]

    reference = basis(theta)
    return reference[0], basis(0), reference


def tilted_mean(query, ensemble, bandwidth):
    overlaps = np.array([np.trace(query @ anchor).real for anchor in ensemble])
    weights = np.exp(bandwidth * (overlaps - 1))
    return np.average(ensemble, axis=0, weights=weights), float(weights.mean())


def commutator(left, right):
    return left @ right - right @ left


def register_step(query, target, reference, bandwidth, step):
    dimension = len(query)
    swap = np.eye(dimension**2).reshape((dimension,) * 4).swapaxes(0, 1).reshape(dimension**2, -1)
    register = query
    for mixture, side in ((target, 1), (reference, -1)):
        for phase in (-1, 1):
            rotation = np.eye(dimension) + (phase * 1j - 1) * query
            anchor = rotation @ mixture @ rotation.conj().T
            angle = -side * phase * step * bandwidth / 2
            gate = np.cos(angle) * np.eye(dimension**2) - 1j * np.sin(angle) * swap
            joint = gate @ np.kron(register, anchor) @ gate.conj().T
            register = np.trace(joint.reshape((dimension,) * 4), axis1=1, axis2=3)
    return register


def evaluate(settings, cell):
    query, target, reference = scenario(cell)
    bandwidth = settings["bandwidth"]
    positive, accept_p = tilted_mean(query, target, bandwidth)
    negative, accept_q = tilted_mean(query, reference, bandwidth)
    witness = bandwidth * (positive - negative)
    field = commutator(query, commutator(query, witness))
    direct = -1j * commutator(witness, query)
    field_norm = float(np.linalg.norm(field))
    # The direct Hamiltonian is orthogonal to the desired velocity in the HS metric.
    oracle_check = abs(float(np.vdot(direct, field).real))
    moment_gap = None
    if cell["id"] in ("unbiased", "matched"):
        z = np.diag([1, -1])

        def second_moment(states):
            return np.mean([np.trace(state @ z).real**2 for state in states])

        moment_gap = float(second_moment(target) - second_moment(reference))
        expected_gap = float(cell["id"] == "unbiased")
        oracle_check = max(oracle_check, field_norm, abs(moment_gap - expected_gap))
    elif cell["id"] == "rotated":
        angle = np.pi / 3
        derivative = np.array([[-np.sin(angle), np.cos(angle)], [np.cos(angle), np.sin(angle)]]) / 2
        analytic = -0.5 * bandwidth * np.sin(angle) * np.tanh(0.5 * bandwidth * np.cos(angle))
        oracle_check = max(oracle_check, abs(np.vdot(derivative, field).real - analytic))

    curve = []
    defect = 0.0
    for step in settings["steps"]:
        output = register_step(query, positive, negative, bandwidth, step)
        error = float(np.linalg.norm((output - query) / step - field))
        defect = max(defect, float(np.linalg.norm(output - output.conj().T)),
                     float(abs(np.trace(output) - 1)), float(-np.linalg.eigvalsh(output).min()))
        curve.append({"eta": step, "slope_error": error, "purity": float(np.trace(output @ output).real)})
    final = curve[-1]["slope_error"]
    relative = final / field_norm if "relative_limit" in cell else None
    metrics = {"slope_error": final, "halving_ratio": curve[-2]["slope_error"] / final,
               "density_defect": defect, "oracle_check": float(oracle_check)}
    if relative is not None:
        metrics["relative_error"] = relative
    return {"metrics": metrics, "curve": curve, "field_norm": field_norm, "z2_gap": moment_gap,
            "direct_slope_error": float(np.linalg.norm(direct - field)),
            "acceptance": {"P": accept_p, "Q": accept_q},
            "resources": {"register_qubits": int(np.log2(len(query))), "registers": 2,
                          "partial_swaps_per_step": 4, "accepted_anchors_per_side": 2,
                          "physical_shots_executed": 0}}


if __name__ == "__main__":
    request = json.load(sys.stdin)
    print(json.dumps(evaluate(request["settings"], request["cell"]), allow_nan=False))
