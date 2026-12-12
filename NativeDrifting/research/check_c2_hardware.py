"""NATIVE-017 fixed-gate identity and compatibility checks, via research/run.py."""
import json
from pathlib import Path
import sys

import c2_pilot as prior
import numpy as np
from qiskit.quantum_info import Operator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import c2_hardware as hw

io = prior.io
MODES = ("compact", "direct")


def require(test, reason):
    if not test:
        raise ValueError(reason)


def main(settings):
    jobs, previous, manifest = prior.inputs()
    sig = io.digest(io.canonical(manifest))
    root = prior.BASE/sig[:16]
    require(sig == settings["parent"] == hw.SOURCE and io.read(root/"manifest.json") == manifest,
            "NATIVE-016 signature mismatch")
    rows = [prior.read_job(root, sig, j) for j in jobs]
    expected = dict(signature=sig, split="dev", **prior.summary(jobs, previous, rows))
    require(io.read(root/"summary.json") == expected, "NATIVE-016 summary changed")

    rng = np.random.default_rng(settings["seed"])
    metrics = dict.fromkeys(("max_unitary", "max_inverse", "max_shift", "max_bell_gradient",
                             "max_qiskit", "max_fd", "models", "trials"), 0)
    shifts = 0
    receipts = {}
    bills = {}

    def compare(key, x, y):
        err = float(np.max(np.abs(x-y)))
        require(np.isfinite(err), f"Nonfinite {key}")
        metrics[key] = max(metrics[key], err)

    for j, row in zip(jobs, rows, strict=True):
        receipts[j["key"]] = io.digest(io.canonical(row))
        n = prior.CELLS[j["seed"][1]][1]
        u = rng.uniform(-1, 1, (settings["latent_count"], n))
        u[:3] = [np.zeros(n), np.ones(n), -np.ones(n)]
        theta = np.array(row["curve"]["262144"]["theta"])
        ref = prior.C2(n, j["variant"], theta, prior.KAPPA)
        ref_in = ref.encode(u)
        target = ref.evaluate(ref_in, theta)
        source = ref.draw(rng, len(u))
        baseline = [ref.shifted(ref_in, pos) for pos in range(len(ref.groups))]
        for mode in MODES:
            m = hw.C2.from_receipt(root/(j["key"]+".json"), mode=mode)
            enc = m.encode(u)
            v = m.evaluate(enc, m.theta)
            compare("max_unitary", v, target)
            compare("max_inverse", v.conj().transpose(0, 2, 1) @ target, np.eye(2**n))
            qc = m.circuit(u[-1])
            ops = qc.count_ops()
            wanted = 0 if n == 1 else (2 if mode == "compact" else 4)
            require(set(ops) <= {"rx","ry","rz","cx"} and ops.get("cx", 0) == wanted
                    and m.cx_count == wanted and qc.num_parameters == 0, "Non-fixed entangler")
            require(m.template().num_parameters == m.rotations and m.groups == ref.groups, "Gate slots")
            compare("max_qiskit", Operator(qc).data, target[-1])
            compare("max_qiskit", Operator(m.circuit(u[-1], inverse=True)).data, target[-1].conj().T)
            for pos, (cols, jac, pair) in enumerate(baseline):
                indices, direction, shifted = m.shifted(enc, pos)
                require(cols == indices and np.array_equal(jac, direction), "Chain factor mismatch")
                compare("max_shift", np.array(shifted), np.array(pair))

                def gradient(mats):
                    high, low = [prior.bell_success(x, source, False) for x in mats]
                    return (high-low)[:, None]*direction/2

                compare("max_bell_gradient", gradient(shifted), gradient(pair))
                if metrics["models"] < 6:
                    for sign, value in zip((1, -1), shifted):
                        circuit = m.circuit(u[-1], position=pos, sign=sign)
                        compare("max_qiskit", Operator(circuit).data, value[-1])
                    for idx, derivative in zip(cols, gradient(shifted).T):
                        step = np.zeros_like(theta)
                        step[idx] = 1e-5
                        hi, lo = [prior.bell_success(m.evaluate(enc, t), source, False)
                                  for t in (theta+step, theta-step)]
                        compare("max_fd", (hi-lo)/2e-5, derivative)
                shifts += 2*len(u)
        metrics["models"] += 1

    # Include singular Euler coordinates and large angles, not just trained angles.
    special = np.array([[0.,0.], [1.,1.], [1.,-1.], [.4,-.6], [1e-14,0.]])
    for g, h in ((0.,0.), (np.pi,0.), (0.,-np.pi), (np.pi/2,np.pi/2),
                 (np.pi/2,-np.pi/2), (7*np.pi,4*np.pi), (1e-14, np.pi+1e-14)):
        theta = np.r_[rng.normal(size=10), g, h]
        m = hw.C2(2, "full", theta)
        ref = prior.C2(2, "full", theta, prior.KAPPA)
        target = ref.evaluate(ref.encode(special), theta)
        compare("max_unitary", m.evaluate(m.encode(special), theta), target)
        compare("max_qiskit", Operator(m.circuit(special[0])).data, target[0])

    for cell in (4, 5):
        seed = (settings["seed"], cell, 0, 0)
        teacher = prior.teacher_for(*seed[:3])
        limit = settings["training_reads"]
        for arm in ("full", "lean"):
            for mode in MODES:
                result = hw.train(teacher, seed, arm, prior.SPEC, prior.CONFIG[str(cell)],
                                  (limit//2,limit), mode=mode)
                saved = json.loads(io.canonical(result))
                m = hw.C2.from_training(saved)
                bill = saved["executed"]
                require(bill["max_replay"] <= 128 and bill["teacher"]+bill["student"] == bill["inverse"] == limit
                        and bill["student_cx"] == m.cx_count*(bill["student"]+bill["inverse"])
                        and saved["curve"][str(limit)]["updates"] > 0
                        and saved["curve"][str(limit//2)]["paid"]["inverse"] <= limit//2,
                        "Training bill mismatch")
                latent = rng.uniform(-1, 1, teacher.n)
                ref = prior.C2(teacher.n, arm, m.theta, prior.KAPPA)
                compare("max_qiskit", Operator(m.circuit(latent)).data,
                        ref.evaluate(ref.encode(latent[None]), m.theta)[0])
                bills[f"{cell}/{arm}/{mode}"] = bill
                metrics["trials"] += 1

    return dict(metrics=metrics, parent=sig, receipts_digest=io.digest(io.canonical(receipts)),
                training=bills, shifted_matrices=shifts, source="finite-readout simulation and exact matrices")


if __name__ == "__main__":
    print(json.dumps(main(json.load(sys.stdin)["settings"]), allow_nan=False))
