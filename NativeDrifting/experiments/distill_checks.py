"""Independent gates, gradients, channel identifiability and truncated-shot checks."""
import numpy as np
from scipy.linalg import expm

from distill_circuits import (BudgetEnd, Device, I, X, Z, bell_basis, circuit, generators,
                              local_bell, overlaps, score, tensor)


def run():
    rng = np.random.default_rng(8813)
    for n in (2, 3):
        d = 2**n
        angles = rng.normal(size=2*len(generators(n)))
        expected = np.eye(d, dtype=complex)
        for a, p in zip(angles, generators(n)*2):
            expected = expm(-.5j*a*p) @ expected
        v = circuit(angles, n)
        np.testing.assert_allclose(v, expected, atol=1e-12)
        u = np.stack([circuit(rng.normal(size=len(angles)), n) for _ in range(3)])
        refs = np.stack([v, circuit(-angles, n)])
        phi = np.eye(d).reshape(-1)/np.sqrt(d)
        choi = np.kron(np.eye(d), v) @ phi
        true_f = [abs(np.vdot(choi, np.kron(np.eye(d), a) @ phi))**2 for a in u]
        np.testing.assert_allclose(overlaps(v[None], u)[0], true_f, atol=1e-12)
        probs = local_bell(u @ v.conj().T, n)
        np.testing.assert_allclose(probs[:, 0], true_f, atol=1e-12)
        np.testing.assert_allclose(probs.sum(axis=1), 1, atol=1e-12)
        one_x = tensor([X]+[I]*(n-1))
        np.testing.assert_allclose(local_bell(one_x[None], n)@bell_basis(n)[1], 1-1/n, atol=1e-12)
        # Derivative of the log-density ratio with references held fixed.
        j, eps, lam = 1, 1e-5, 2.
        def fidelity(offset, anchors):
            shifted = angles.copy()
            shifted[j] += offset
            return overlaps(circuit(shifted,n)[None], anchors)[0]
        def score_potential(offset):
            return sum(sign*np.log(np.exp(lam*(fidelity(offset, anchors)-1)).mean())
                       for sign, anchors in ((1,u),(-1,refs)))
        field = 0.
        for sign, anchors in ((1,u),(-1,refs)):
            tilt = np.exp(lam*(fidelity(0,anchors)-1))
            shift = (fidelity(np.pi/2,anchors)-fidelity(-np.pi/2,anchors))/2
            field += sign*lam*np.average(shift, weights=tilt)
        np.testing.assert_allclose(field, (score_potential(eps)-score_potential(-eps))/(2*eps), atol=1e-9)
        self_shift = fidelity(np.pi/2,v[None])-fidelity(-np.pi/2,v[None])
        np.testing.assert_allclose(self_shift, 0, atol=1e-12)
        device = Device(u, n, 9, rng)
        device.freeze(refs)
        handles = device.draw("P", 6)
        device.read("P", handles, v)
        try:
            device.read("Q", device.draw("Q", 8), v)
        except BudgetEnd:
            assert device.p == 6 and device.q == 3
        else:
            raise AssertionError("Cap did not interrupt the incomplete request")
    # Equal single-use dephasing channels, different distributions of repeated gates.
    bank = np.stack((I, Z))
    other = np.stack([expm(sign*.25j*np.pi*Z) for sign in (-1,1)])
    np.testing.assert_allclose(sum(np.kron(a.conj(),a) for a in bank),
                               sum(np.kron(a.conj(),a) for a in other), atol=1e-12)
    metrics = score(bank, other, np.eye(2))
    np.testing.assert_allclose(metrics["process_ot"], .5, atol=1e-12)
    assert metrics["two_copy_moment_hs2"] > .1
    np.testing.assert_allclose(score(bank, bank[::-1], np.eye(2))["process_ot"], 0, atol=1e-12)
    print("Passed gate, Choi, Bell, frozen-gradient, budget and identifiability checks.")


if __name__ == "__main__":
    run()
