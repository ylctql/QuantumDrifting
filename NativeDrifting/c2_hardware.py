"""C2 with fixed controlled-NOTs. See research/notes/NATIVE-017-hardware.md.

NativeDrifting uses big-endian matrix indices. The exported Qiskit circuits map
logical site i to wire n-1-i so that Operator(circuit) agrees without a swap.
"""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/"experiments"))
import c2 as original
from shared_circuits import rng_for
from shared_training import BudgetEnd, screened_gradient

SOURCE = "8acd6560772ab79f6a4c829ebbeaaabe2d3d6fc9736da3ff5727c53e906f9b0d"
SPEC = json.loads((ROOT/"research/protocols/NATIVE-016.json").read_text(encoding="utf-8"))
CX = ("cx", 0, 1)


def _zxz(g, h, phi):
    """ZXZ Euler angles L,T,R of X(h) Z(phi) X(g), including the SU(2) sign."""
    z = np.exp(-.5j*phi)
    ch, sh = np.cos(h/2), np.sin(h/2)
    cg, sg = np.cos(g/2), np.sin(g/2)
    v00 = ch*cg*z - sh*sg*z.conj()
    iv01 = ch*sg*z + sh*cg*z.conj()
    # At a pole the phase of a zero entry can be set to any value.
    a, b = np.angle(v00), np.angle(iv01)
    return -a-b, 2*np.arctan2(abs(iv01), abs(v00)), -a+b


def _compact(x, g, h):
    """Replace ZZ(h) Y(x) ZZ(g) by local Y, CX, local X/Z, CX, local Y.

    Conjugating both wires by X(pi/2) maps Y to Z and ZZ to YY.
    The even and odd parity blocks then see YY as -X and +X, respectively.
    Convert both blocks to ZXZ and combine the Euler angles by half-sums.
    """
    le, te, re = _zxz(-g, -h, x[:, 0]+x[:, 1])
    lo, to, ro = _zxz(g, h, x[:, 0]-x[:, 1])
    yield "ry", 0, (re+ro)/2
    yield "ry", 1, (re-ro)/2
    yield CX
    yield "rx", 0, (to+te)/2
    yield "rz", 1, (to-te)/2
    yield CX
    yield "ry", 0, (le+lo)/2
    yield "ry", 1, (le-lo)/2


def _rotation(name, angle):
    c, s = np.cos(angle/2), np.sin(angle/2)
    if name == "rx":
        return c, -1j*s, -1j*s, c
    if name == "ry":
        return c, -s, s, c
    if name == "rz":
        return c-1j*s, 0, 0, c+1j*s
    raise ValueError(name)


def _unitary(n, count, program):
    """Apply exactly the listed gates to the columns of I, batched by latent."""
    dim = 2**n
    out = np.broadcast_to(np.eye(dim, dtype=complex), (count, dim, dim)).copy()
    for gate, site, value in program:
        if gate == "cx":
            out[:, [2, 3]] = out[:, [3, 2]]
            continue
        a, b, c, d = _rotation(gate, np.asarray(value).reshape(-1, 1, 1))
        start = 1 << (n-1-site)
        step = start*2
        # Consecutive sets of rows differ in the target bit only.
        view = out.reshape(count, dim//step, step*dim)
        left, right = np.split(view, 2, axis=-1)
        left[:], right[:] = a*left+b*right, c*left+d*right
    return out


@lru_cache(8)
def _template(n, topology):
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    qc = QuantumCircuit(n, name="C2")
    params = ParameterVector("angle", sum(op != "cx" for op, _ in topology))
    i = 0
    for op, site in topology:
        if op == "cx":
            qc.cx(1, 0)
        else:
            getattr(qc, op)(params[i], n-1-site)
            i += 1
    return qc, tuple(params)


class C2(original.C2):
    """Same named parameters and shifts as NATIVE-016, fixed CX in both modes."""
    def __init__(self, n, variant, theta, kappa=.25, *, mode="compact"):
        if n not in (1, 2) or variant not in ("full", "lean") or mode not in ("compact", "direct"):
            raise ValueError("Use n=1 or 2, full or lean, compact or direct")
        super().__init__(n, variant, theta, kappa)
        if not np.isfinite(self.theta).all() or not np.isfinite(kappa):
            raise ValueError("Nonfinite C2 angle")
        self.mode = mode
        self.cx_count = 0 if n == 1 else (2 if mode == "compact" else 4)
        # Number of physical rotations depending on the latent (before transpilation).
        self.fused = 10 if self.cx_count == 2 else self.fused
        self.rotations = sum(gate != "cx" for gate, _, _ in self._gates(np.zeros((1,n)), self.theta))

    @classmethod
    def from_training(cls, result, budget=None, *, mode=None):
        """Restore a JSON-compatible result from train(), including intermediate cuts."""
        if budget is None:
            budget = max(map(int, result["curve"]))
        obj = cls(result["n"], result["variant"], result["curve"][str(budget)]["theta"],
                  result["kappa"], mode=mode or result["mode"])
        if list(obj.labels) != result["labels"]:
            raise ValueError("Parameter order changed")
        return obj

    @classmethod
    def from_receipt(cls, path, budget=262144, *, mode="compact"):
        record = json.loads(Path(path).read_text(encoding="utf-8"))
        body = record["body"]
        raw = json.dumps(body, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
        if hashlib.sha256(raw).hexdigest() != record["sha256"] or body["signature"] != SOURCE:
            raise ValueError("Not a valid NATIVE-016 trajectory")
        row = body["result"]
        n = {4: 1, 5: 2, 0: 2}[row["seed"][1]]
        gen = cls(n, row["variant"], row["curve"][str(budget)]["theta"], SPEC["kappa"], mode=mode)
        if list(gen.labels) != row["labels"]:
            raise ValueError("Parameter order changed")
        return gen

    def encode(self, u):
        u = np.asarray(u, dtype=float)
        if u.ndim != 2 or u.shape[1] != self.n or not len(u) or not np.isfinite(u).all():
            raise ValueError("Expected nonempty latent batch of shape (batch, n)")
        return u, None

    def _gates(self, u, theta, shift_site=None, shift=0.):
        """Single source of truth for simulation, training and Qiskit binding."""
        if self.phase:
            yield "rz", 0, theta[0]+theta[1]*u[:, 0]+shift
            return
        v = dict(zip(self.labels, theta, strict=True))
        x = self.k*u
        for i in range(self.n):
            yield "rz", i, x[:, i]
            yield "rx", i, v[f"a{i}"]
            yield "rz", i, v[f"b{i}"]
        if self.n == 1:
            yield "ry", 0, x[:, 0]
        elif self.mode == "direct":
            yield CX
            yield "rz", 1, v["g0"]
            yield CX
            yield "ry", 0, x[:, 0]
            yield "ry", 1, x[:, 1]
            yield CX
            yield "rz", 1, v["g1"]
            yield CX
        else:
            yield from _compact(x, v["g0"], v["g1"])
        for i in range(self.n):
            yield "rx", i, v[f"c{i}"]
            phi = v.get(f"d{i}", 0.) + v[f"s{i}"]*u[:, i]
            yield "rz", i, phi+shift if shift_site == i else phi

    def evaluate(self, encoded, theta, shift_site=None, shift=0.):
        u = encoded[0]
        return _unitary(self.n, len(u), self._gates(u, theta, shift_site, shift))

    def bindings(self, u, *, position=None, sign=1):
        """One row per event. Shift logical angles before recomputing compiled rotations."""
        batch = self.encode(u)[0]
        theta = self.theta.copy()
        site, extra = None, 0.
        if position is not None:
            if not 0 <= position < len(self.groups) or sign not in (-1, 1):
                raise ValueError("Invalid shift position or sign")
            group = self.groups[position]
            if group[-1].startswith(("s", "w")):
                site = 0 if self.phase else int(group[-1][1:])
                extra = sign*np.pi/2
            else:
                theta[self.labels.index(group[0])] += sign*np.pi/2
        return np.column_stack([np.broadcast_to(val, (len(batch),))
                                for op, _, val in self._gates(batch, theta, site, extra) if op != "cx"])

    def _circuit(self):
        gates = self._gates(np.zeros((1,self.n)), self.theta)
        return _template(self.n, tuple((gate, site) for gate, site, _ in gates))

    def template(self):
        """A copy of the fixed circuit. Bind columns from bindings() in ParameterVector order."""
        return self._circuit()[0].copy()

    def circuit(self, u, *, position=None, sign=1, inverse=False):
        qc, params = self._circuit()
        row = self.bindings([u], position=position, sign=sign)[0]
        result = qc.assign_parameters(dict(zip(params, row, strict=True)))
        return result.inverse() if inverse else result


class FixedDevice(original.C2Device):
    def bill(self):
        b = super().bill()
        calls = b["student"] + b["inverse"]
        b["student_cx"] = self._student.cx_count * calls
        b["student_rotations"] = self._student.rotations * calls
        return b


def train(teacher, seed, variant, spec, config, cuts, *, mode="compact"):
    """Finite-copy simulation with the same cuts and seeds as the signed C2 trainer."""
    cuts = tuple(cuts)
    if not cuts or min(cuts) < 1:
        raise ValueError("At least one positive cutoff is needed")
    rate, local, batch = config
    shots = 32//batch
    init = original.initialize(teacher.n, seed, variant, spec)
    model = C2(teacher.n, variant, init, spec["kappa"], mode=mode)
    width = len(model.groups)
    pending = sorted(set(cuts), reverse=True)
    device = FixedDevice(teacher, model, (*seed, 2), pending[0])
    latent, order_rng, screen = [rng_for(*seed, i) for i in (3, 4, 5)]
    first, second = np.zeros_like(init), np.zeros_like(init)
    curve, steps = {}, 0

    def save(bill):
        curve[str(pending.pop())] = dict(paid=bill, updates=steps, theta=model.theta.tolist())

    while pending:
        before = device.bill()
        if steps % width == 0:
            order = order_rng.permutation(width)
        pos = order[steps % width]
        inputs = model.encode(model.latent(latent, batch))
        readers = model.evaluate(inputs, model.theta)
        cols, jac, shifted = model.shifted(inputs, pos)
        try:
            gradient = (screened_gradient(device, 0, readers, shifted, shots, local, screen)
                        - screened_gradient(device, 1, readers, shifted, shots, local, screen))
        except BudgetEnd:
            while pending:
                save(before)
            break
        used = sum(device.reads)
        while pending and pending[-1] < used:
            save(before)
        # Weight each query's slope by its own latent before reducing the batch.
        g = gradient @ jac / batch
        t = steps//width + 1
        first[cols] = .9*first[cols] + .1*g
        second[cols] = .999*second[cols] + .001*g*g
        model.theta[cols] += rate*(first[cols]/(1-.9**t))/(np.sqrt(second[cols]/(1-.999**t))+1e-8)
        if model.phase and model.theta[1] < 0:
            model.theta[1] *= -1
            first[1] *= -1
        steps += 1
        if pending and pending[-1] == used:
            save(device.bill())
    return dict(initial=init.tolist(), curve=curve, executed=device.bill(), mode=mode,
                variant=variant, n=teacher.n, labels=list(model.labels), kappa=model.k)
