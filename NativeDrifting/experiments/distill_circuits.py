"""Gate sequences, paid forward-query simulator and isolated process scorer for NATIVE-008."""
from functools import lru_cache
from itertools import product

import numpy as np
from scipy.optimize import linear_sum_assignment


I, X, Y, Z = np.array([np.eye(2), [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], np.diag([1, -1])], complex)


def tensor(factors):
    result = np.ones((1, 1), complex)
    for factor in factors:
        result = np.kron(result, factor)
    return result


@lru_cache(None)
def generators(n):
    # Execution order in every layer: RX on each site, RZ on each site, RZZ on each bond.
    terms = [[p if q == target else I for q in range(n)] for p in (X, Z) for target in range(n)]
    terms += [[Z if q in (bond, bond+1) else I for q in range(n)] for bond in range(n-1)]
    return [tensor(term) for term in terms]


def circuit(angles, n):
    basis = generators(n)
    unitary = np.eye(2**n, dtype=complex)
    for angle, pauli in zip(angles, basis*(len(angles)//len(basis)), strict=True):
        unitary = np.cos(angle/2)*unitary - 1j*np.sin(angle/2)*(pauli @ unitary)
    return unitary


def teachers(n, count, layers, rng):
    # Disordered transverse/longitudinal Ising evolution by first-order product formula.
    field = rng.uniform(.45, 1.55, (count, 3*n-1)) * rng.choice([-1, 1], (count, 3*n-1))
    return np.stack([circuit(np.tile(f/layers, layers), n) for f in field]), field


def overlaps(left, right):
    return abs(left.reshape(len(left), -1).conj() @ right.reshape(len(right), -1).T / left.shape[1])**2


@lru_cache(None)
def bell_basis(n):
    words = list(product(range(4), repeat=n))
    paulis = np.stack([tensor([(I, X, Y, Z)[i] for i in w]) for w in words])
    return paulis, np.array([w.count(0)/n for w in words])


def local_bell(relative, n):
    paulis, _ = bell_basis(n)
    return abs(np.einsum("aij,kij->ka", paulis.conj(), relative)/2**n)**2


def product_inputs(n, shots, rng):
    psi = np.ones((shots, 1), complex)
    for _ in range(n):
        site = rng.normal(size=(shots, 2)) + 1j*rng.normal(size=(shots, 2))
        site /= np.linalg.norm(site, axis=1, keepdims=True)
        psi = (psi[:, :, None]*site[:, None, :]).reshape(shots, -1)
    return psi


class BudgetEnd(Exception):
    """The last update did not have enough paid measurements to finish."""


class Device:
    """Opaque event handles can be repeated; only sampled readouts reach the optimizer."""

    def __init__(self, target, n, limit, rng):
        self._target = target
        self.n, self.limit, self.rng = n, limit, rng
        self.p = self.q = self.product_reads = self.proposals = self.rejections = 0
        self._handles = {"P": [], "Q": []}

    def freeze(self, reference):
        self._pools = {"P": self._target, "Q": reference}
        self._handles["Q"] = []

    def draw(self, side, size):
        lookup = self._handles[side]
        first = len(lookup)
        lookup.extend(self.rng.integers(len(self._pools[side]), size=size))
        return np.arange(first, first+size)

    def read(self, side, handles, inverse_of, mode="global", inputs=None):
        wanted = len(handles)
        count = min(wanted, self.limit-self.p-self.q)
        if not count and wanted:
            raise BudgetEnd
        if side == "P":
            self.p += count
        else:
            self.q += count
        pool = self._pools[side]
        idx = np.fromiter((self._handles[side][h] for h in handles[:count]), int, count=count)
        relative = inverse_of.conj().T @ pool
        if mode in ("local", "local-ot"):
            if mode == "local":
                # QAQC prepares (U x V*)|Phi>, i.e. the Bell syndrome of U V†.
                relative = pool @ inverse_of.conj().T
            probabilities = local_bell(relative, self.n)[idx]
            cdf = np.cumsum(probabilities, axis=1)
            cdf[:, -1] = 1.
            word = (self.rng.random(count)[:, None] > cdf).sum(axis=1)
            measured = bell_basis(self.n)[1][word]
        else:
            if mode == "product":
                self.product_reads += count
                psi = inputs[:count]
                prob = abs(np.einsum("bi,bij,bj->b", psi.conj(), relative[idx], psi))**2
            elif mode == "global":
                prob = abs(relative.trace(axis1=1, axis2=2)/2**self.n)[idx]**2
            else:
                raise ValueError(mode)
            measured = (self.rng.random(count) < np.clip(prob, 0, 1)).astype(float)
        if count < wanted:
            raise BudgetEnd
        return measured

    def bill(self, teacher_layers, student_layers):
        shots = self.p+self.q
        # RZZ = CX-RZ-CX; Bell preparation/decoding costs 2n CX per Bell shot.
        teacher_cx, student_cx = [2*(self.n-1)*k for k in (teacher_layers, student_layers)]
        bell_cx = 2*self.n*(shots-self.product_reads)
        return {"teacher_forward": self.p, "student_forward": self.q, "student_inverse": shots,
                "product_readouts": self.product_reads, "bell_readouts": shots-self.product_reads,
                "screen_proposals": self.proposals, "screen_rejections": self.rejections,
                "logical_cx": self.p*teacher_cx+(self.q+shots)*student_cx+bell_cx}


def score(target, student, probes):
    dim = target.shape[1]
    cross = np.clip(overlaps(target, student), 0, 1)
    ti, si = linear_sum_assignment(1-cross)
    # Use ONE process-level matching for all previously unseen quantum inputs.
    relative = student[si].conj().transpose(0, 2, 1) @ target[ti]
    probe_f = abs(np.einsum("hi,kij,hj->kh", probes.conj(), relative, probes))**2
    moment = (np.mean(overlaps(target, target)**2) + np.mean(overlaps(student, student)**2)
              - 2*np.mean(cross**2))
    error = float(np.mean(1-cross[ti, si]))
    return {"process_ot": error, "matched_average_gate_infidelity": dim/(dim+1)*error,
            "heldout_haar_infidelity": float(1-probe_f.mean()), "two_copy_moment_hs2": float(max(0., moment))}
