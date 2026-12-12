"""Exact identities for the proposed shared circuit. No teacher data, fitting or shots.

Run from NativeDrifting with python -B -X utf8 research/notes/reupload-structure-check.py
The angle order in theta is (a, b, c, d, s, gamma1, gamma2), each of the first
five is a length-n vector. The last two are absent for n=1.
"""
import numpy as np

X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1., -1.])
H = np.pi/2
K = .25


def rotation(axis, angle):
    return np.cos(angle/2)*np.eye(len(axis))-1j*np.sin(angle/2)*axis


def local(axis, angles):
    out = np.ones((1, 1))
    for angle in angles:
        out = np.kron(out, rotation(axis, angle))
    return out


def circuit(u, theta):
    n = len(u)
    if n not in (1, 2) or len(theta) != 5*n + 2*(n-1):
        raise ValueError("Expected 5 angles on one qubit or 12 on two")
    a, b, c, d, s = theta[:5*n].reshape(5, n)
    first, second = (np.eye(2), np.eye(2)) if n == 1 else (
        rotation(np.kron(Z, Z), theta[-2]), rotation(np.kron(Z, Z), theta[-1]))
    return (local(Z, d+s*u) @ local(X, c) @ second @ local(Y, K*u)
            @ first @ local(Z, b) @ local(X, a) @ local(Z, K*u))


def check_phase():
    errors = []
    for mu in (-.3, 0., .3):
        for w in (.6, .8, 1.):
            theta = np.array([-H, 0., H, mu, w-2*K])
            for u in np.linspace(-1, 1, 9):
                errors.append(np.max(abs(circuit(np.array([u]), theta)-rotation(Z, mu+w*u))))
    np.testing.assert_allclose(errors, 0., atol=1e-14)
    print(f"Phase identity: {len(errors)} points, max absolute error {max(errors):.3g}")


def check_zz():
    u = np.array([1., 0.])
    for j in (0, 1):
        theta = np.array([-H, 0., 0., 0., H, 0., 0., 0., K, K, 0., 0.])
        for angle in (0., H, np.pi):
            theta[10+j] = angle
            relative = circuit(u, theta).conj().T @ circuit(-u, theta)
            fe = abs(np.trace(relative)/4)**2
            predicted = (np.cos(2*K)*np.cos(K)-np.cos(angle)*np.sin(2*K)*np.sin(K))**2
            np.testing.assert_allclose(fe, predicted, atol=1e-14, rtol=0)
            # A single tensor product has operator Schmidt rank one.
            rearranged = relative.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4)
            rank = np.linalg.matrix_rank(rearranged, tol=1e-10)
            assert rank == (2 if angle == H else 1)
            print(f"RZZ {j+1}, gamma={angle:.6f}, F={fe:.9f}, relative rank={rank}")


def sensitivity():
    # A deliberately nonsymmetric example. The rank is local to this witness.
    theta = np.array([-.9, -1.05, .25, -.35, 1.3, 1.2, -.28, .3, .31, .24, .48, -.35])
    grid = np.linspace(-1, 1, 7)
    left = np.array([[p, q] for p in grid for q in grid])
    right = np.array([[q, r] for r in grid for q in grid[::-1]])

    def pair_fidelity(t):
        a = np.stack([circuit(x, t) for x in left])
        b = np.stack([circuit(x, t) for x in right])
        return abs(np.einsum("bij,bij->b", a.conj(), b)/4)**2

    # Differentiate both samples. This diagnostic is not the frozen-query training rule.
    for step in (1e-4, 1e-5):
        jac = np.stack([(pair_fidelity(theta+v*step)-pair_fidelity(theta-v*step))/(2*step)
                        for v in np.eye(len(theta))], axis=1)
        sv = np.linalg.svd(jac, compute_uv=False)
        rank = np.count_nonzero(sv > 1e-7)
        assert rank == 10 and np.linalg.matrix_rank(jac[:, -2:], tol=1e-7) == 2
        np.testing.assert_allclose(jac[:, 6:8], 0., atol=1e-8)
        print(f"49 pairs, step {step:g}, rank {rank} at 1e-7, active singular values {sv[9]:.3g} to {sv[0]:.3g}")


if __name__ == "__main__":
    check_phase()
    check_zz()
    sensitivity()
