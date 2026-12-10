"""Compile pinned upstream circuits into the small offline NATIVE-005 data bank."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import numpy as np
from qiskit import qasm2
from qiskit.quantum_info import Statevector
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "runs/NATIVE-005/sources"


def partition(states, labels):
    fidelity = abs(states.conj() @ states.T)**2
    count, groups = connected_components(fidelity >= .9999, directed=False)
    reps = []
    for j in range(count):
        members = np.flatnonzero(groups==j)
        reps.append(members[np.argmax(fidelity[np.ix_(members,members)].mean(axis=1))])
    reps = np.array(reps)
    if any(len(np.unique(labels[groups==j]))!=1 for j in range(count)):
        raise ValueError("A near-duplicate group spans Hamiltonian labels")
    rng = np.random.default_rng(5087193)
    assign = np.full(count,-1,dtype=int)
    for label in range(5):
        ids = rng.permutation(np.flatnonzero(labels[reps]==label))
        if len(ids)<4:
            assign[ids[:1]] = 2
            assign[ids[1:]] = 3
        else:
            for bank,part in enumerate(np.split(ids,[6,10,len(ids)-8])):
                assign[part] = bank
    assert np.all(assign>=0)
    split = assign[groups]
    gap = float(fidelity[split[:,None] != split].max())
    sizes = [np.bincount(labels[reps][assign==j],minlength=5).tolist() for j in range(4)]
    if gap >= .9999 or min(map(sum,sizes))<=0:
        raise ValueError(f"Invalid group split {sizes}")
    return assign, reps, {"groups_by_split_and_label":sizes,
                            "circuits_per_group":np.bincount(groups).tolist(),
                            "max_between_split_fidelity":gap, "groups":int(count)}


def main():
    from importlib.metadata import version
    folder = DATA/"vqe-upstream/data/qasm/04qubit"
    files = sorted(folder.glob("label*/*.qasm"))
    if len(files) != 1500:
        raise ValueError("Expected 1500 four-qubit circuits")
    states, labels = [], []
    h = sha256()
    start = last = time.monotonic()
    tty = sys.stderr.isatty()
    try:
        for i, path in enumerate(files):
            raw = path.read_bytes()
            h.update(path.relative_to(folder).as_posix().encode()+b"\0"+sha256(raw).digest())
            circuit = qasm2.loads(raw.decode(), custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
            states.append(Statevector.from_instruction(circuit).data)
            labels.append(int(path.parent.name[5:]))
            now = time.monotonic()
            if i == 0 or now-last >= (.4 if tty else 30):
                n = i+1
                msg = f"VQE QASM {n}/{len(files)} {now-start:.1f}s ETA {(now-start)*(len(files)-n)/n:.1f}s"
                print(("\r"+msg.ljust(80)) if tty else msg, file=sys.stderr,end="" if tty else "\n",flush=True)
                last = now
    finally:
        print(f"\nVQE QASM {len(states)}/{len(files)}  {time.monotonic()-start:.1f}s",file=sys.stderr)
    states, labels = np.array(states), np.array(labels)
    np.testing.assert_allclose(np.linalg.norm(states,axis=1), 1, atol=1e-10,rtol=0)
    split, reps, info = partition(states, labels)
    np.savez_compressed(DATA/"vqe4.npz", states=states[reps], labels=labels[reps], split=split,
                        files=[files[i].relative_to(folder).as_posix() for i in reps])
    info.update(qiskit=version("qiskit"), qasm_digest=h.hexdigest(),
                vqe_revision="e068fc4140553ee2ab7e0c11c2e7c60867ebb75a",
                ntangled_revision="f3a68ffeb459e8775dec016bcae2cdcfa1d370e4",
                bank_sha256=sha256((DATA/"vqe4.npz").read_bytes()).hexdigest())
    (DATA/"provenance.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf8")
    print(json.dumps(info))


if __name__ == "__main__":
    main()
