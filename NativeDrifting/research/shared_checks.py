"""Small independent checks for the new continuous-source simulator."""
import numpy as np
from scipy.linalg import expm

from distill_circuits import I, X, Y, Z, bell_basis, circuit, local_bell, tensor
from shared_circuits import CELLS, Student, Teacher, circuits, grid, rng_for
from shared_scoring import fidelity
from shared_training import Device, bell_success, train


def check():
    rng = rng_for(140014)
    for n in (1, 2, 4, 6):
        angles = rng.normal(size=(2, 2*(3*n-1)))
        np.testing.assert_allclose(circuits(angles, n), [circuit(a, n) for a in angles], atol=1e-11)
    for k in (4, 8, 16):
        h = grid(k)
        np.testing.assert_allclose(h@h.T, np.eye(k), atol=1e-12)
        a, g = rng.normal(size=(k, 10)), rng.normal(size=(k, 10))
        np.testing.assert_allclose(h@(h.T@a+.03*h.T@g), a+.03*g, atol=1e-12)
    for idx, (_, n) in enumerate(CELLS):
        source = Teacher(idx, rng_for(111, idx))
        u = source.draw(rng_for(999), 3)
        np.testing.assert_allclose(u.conj().transpose(0, 2, 1)@u, np.broadcast_to(np.eye(2**n), u.shape), atol=1e-11)
        if source.family == "exchange":
            fields = rng_for(999).uniform(-source.width, source.width, (3, n))[0]
            ham = np.zeros((2**n, 2**n), complex)
            for j in range(n):
                ham += fields[j]/2 * tensor([Z if h==j else I for h in range(n)])
            for j in range(n-1):
                for p in (X, Y, Z):
                    ham += tensor([p if h in (j, j+1) else I for h in range(n)])/4
            np.testing.assert_allclose(u[0], expm(-1j*source.duration*ham), atol=1e-11)
    n = 3
    a, b = rng.normal(size=(2, 2*(3*n-1)))
    v, u = (circuits(x[None], n) for x in (a, b))
    rel = v.conj().transpose(0, 2, 1)@u
    exact = local_bell(rel, n) @ bell_basis(n)[1]
    np.testing.assert_allclose(bell_success(v, u, True), exact, atol=1e-12)
    for local in (False, True):
        def prob(x):
            return bell_success(circuits(x[None], n), u, local)
        direction = np.eye(len(a))[3]
        np.testing.assert_allclose((prob(a+np.pi/2*direction)-prob(a-np.pi/2*direction))/2,
                                   (prob(a+1e-5*direction)-prob(a-1e-5*direction))/2e-5, atol=1e-9)
    A = np.stack((I, Z))
    B = np.stack(((I+1j*Z)/np.sqrt(2), (I-1j*Z)/np.sqrt(2)))
    distance = lambda l, r: np.sqrt(1-fidelity(l, r)).mean()
    np.testing.assert_allclose(2*distance(A,B)-distance(A,A)-distance(B,B), np.sqrt(2)-1, atol=3e-8)
    t = Teacher(4, rng)
    dev = Device(t, Student("shared", np.zeros((4,4)), 1), (9,), 256)
    events = dev.draw(0, 3)
    np.testing.assert_allclose(bell_success(events[0], events[0], False), 1., atol=1e-12)
    counts = dev.read(0, events, np.arange(3), events[0], 3, False)
    np.testing.assert_array_equal(counts, [3,3,3])
    for arch in ("branch","shared"):
        for rule in ("qdm","ot"):
            rows, bill, _ = train(t, arch, rule, 8, (.03,True,4), (702,), [512,2048])
            assert bill["max_replay"] <= 128 and bill["teacher"] <= 2048 and bill["inverse"] <= 8192
            assert rows[-1]["updates"] > 0
    print("Checked 10 teacher cells, physical gates, replay, SGD basis change, shift gradients and budgets.", flush=True)
