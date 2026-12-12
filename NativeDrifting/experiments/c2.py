"""NATIVE-016: two C2 parameterizations, finite-readout training and isolated diagnostics."""
from functools import lru_cache

import numpy as np
from shared_circuits import rng_for, spins
from shared_training import BudgetEnd, screened_gradient
from reupload import TotalDevice


@lru_cache(None)
def layout(n, variant):
    """Each tuple contains the independent coordinates fed by one physical gate."""
    if n == 1 and variant == "lean":
        return (("d", "w"),)
    terminal = tuple((f"d{i}", f"s{i}") if variant == "full" else (f"s{i}",) for i in range(n))
    return (tuple((f"{v}{i}",) for v in "abc" for i in range(n))
            + terminal + tuple((f"g{i}",) for i in range(2*(n-1))))


@lru_cache(None)
def names(n, variant):
    return tuple(v for group in layout(n, variant) for v in group)


def initialize(n, seed, variant, spec):
    rng = rng_for(*seed, 16, 1)
    base = np.r_[np.full(n, -np.pi/2), np.zeros(n), np.full(n, np.pi/2),
                 np.tile([0., spec["gain_center"]], n), spec["gamma_center"][:2*(n-1)]]
    full = dict(zip(names(n, "full"), base+rng.normal(0., spec["initial_sd"], len(base)), strict=True))
    if n == 1 and variant == "lean":
        return np.array([full["d0"], abs(full["s0"]+2*spec["kappa"])])
    return np.array([full[key] for key in names(n, variant)])


def kron_batch(gates):
    if len(gates) == 1:
        return gates[0]
    a, b = gates
    return (a[..., :, None, :, None]*b[..., None, :, None, :]).reshape(*a.shape[:-2], 4, 4)


def rx(angles):
    c, s = np.cos(angles/2), -1j*np.sin(angles/2)
    return kron_batch(np.stack((c, s, s, c), axis=-1).reshape(len(angles), 2, 2))


@lru_cache(32)
def factors(n, variant, angles):
    """The u-independent matrices before and after RY. Never cached by sample."""
    v = np.asarray(angles)
    a, b, c = v[:3*n].reshape(3, n)
    if variant == "full":
        d, s = v[3*n:5*n].reshape(n, 2).T
    else:
        d, s = np.zeros(n), v[3*n:4*n]
    g, h = v[-2:] if n == 2 else (0., 0.)
    z = spins(n)
    zz = z.prod(axis=1)
    first = np.exp(-.5j*(z @ b + g*zz))[:, None]*rx(a)
    second = rx(c)*np.exp(-.5j*h*zz)
    return first, second, d, s


class C2:
    def __init__(self, n, variant, theta, kappa):
        self.n, self.variant, self.k = n, variant, kappa
        self.theta = np.array(theta, dtype=float)
        self.phase = n == 1 and variant == "lean"
        self.groups = layout(n, variant)
        self.labels = names(n, variant)
        self.fused = 1 if self.phase else 3*n
        if self.theta.shape != (len(self.labels),):
            raise ValueError("Wrong number of C2 coordinates")

    def latent(self, rng, size):
        return 2*rng.random((size, 3))[:, :self.n]-1

    def encode(self, u):
        if self.phase:
            return u, None
        x = self.k*u
        c, s = np.cos(x.T/2), np.sin(x.T/2)
        ry = kron_batch(np.stack((c, -s, s, c), axis=-1).reshape(self.n, len(u), 2, 2))
        return u, (ry, np.exp(-.5j*(x @ spins(self.n).T)))

    def evaluate(self, encoded, theta, shift_site=None, shift=0.):
        u, pair = encoded
        if self.phase:
            phase = theta[0]+theta[1]*u[:, 0]+shift
            return np.exp(-.5j*phase[:, None, None]*spins(1).T)*np.eye(2)
        ry, initial = pair
        left, right, d, s = factors(self.n, self.variant, tuple(theta))
        angles = d+s*u
        if shift_site is not None:
            angles[:, shift_site] += shift
        final = np.exp(-.5j*(angles @ spins(self.n).T))
        return final[:, :, None]*(right @ (ry @ left))*initial[:, None, :]

    def draw(self, rng, size):
        return self.evaluate(self.encode(self.latent(rng, size)), self.theta)

    def shifted(self, encoded, pos):
        group = self.groups[pos]
        indices = [self.labels.index(x) for x in group]
        direction = np.ones((len(encoded[0]), len(indices)))
        if group[-1].startswith(("s", "w")):
            site = 0 if self.phase else int(group[-1][1:])
            direction[:, -1] = encoded[0][:, site]
            shifted = [self.evaluate(encoded, self.theta, site, sign*np.pi/2) for sign in (1, -1)]
        else:
            delta = np.zeros_like(self.theta)
            delta[indices[0]] = np.pi/2
            shifted = [self.evaluate(encoded, self.theta+sign*delta) for sign in (1, -1)]
        return indices, direction, shifted


class C2Device(TotalDevice):
    def bill(self):
        b = super().bill()
        b["encoding_gates"] = self._student.fused*(b["student"]+b["inverse"])
        return b


def train(teacher, seed, variant, spec, config, cuts):
    rate, local, batch = config
    shots = 32//batch
    init = initialize(teacher.n, seed, variant, spec)
    model = C2(teacher.n, variant, init, spec["kappa"])
    width = len(model.groups)
    pending = sorted(set(cuts), reverse=True)
    device = C2Device(teacher, model, (*seed, 2), pending[0])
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
    return dict(initial=init.tolist(), curve=curve, executed=device.bill())


@lru_cache(None)
def quadrature(n, order):
    x, w = np.polynomial.legendre.leggauss(order)
    grid = np.stack(np.meshgrid(*([x]*n), indexing="ij"), axis=-1).reshape(-1, n)
    return grid, np.prod(np.meshgrid(*([w/2]*n), indexing="ij"), axis=0).ravel()


def diagnose(model, spec, order=10):
    """No teacher or training randomness. Test the ensemble mean and pair geometry separately."""
    n = model.n
    grid, weights = quadrature(n, order)
    pairs = rng_for(spec["diagnostic_seed"], n).uniform(-1, 1, (128, n))
    encoded = model.encode(np.vstack((grid, pairs)))

    def stats(theta):
        u = model.evaluate(encoded, theta).reshape(len(grid)+128, -1)/np.sqrt(2**n)
        v, p = u[:len(grid)], u[len(grid):]
        mean = (v.T * weights) @ v.conj()
        geometry = np.abs(np.sum(p[::2].conj()*p[1::2], axis=1))**2
        return np.r_[mean.real.ravel(), mean.imag.ravel(), geometry]

    h = 1e-5
    j = np.stack([(stats(model.theta+h*e)-stats(model.theta-h*e))/(2*h)
                  for e in np.eye(len(model.theta))], axis=1)

    def spectrum(a):
        s = np.linalg.svd(a, compute_uv=False)
        ratio = s/s[0] if s[0] > 1e-12 else np.zeros_like(s)
        return dict(rank=int(sum(ratio > spec["rank_rtol"])), strong=int(sum(ratio > spec["weak_rtol"])),
                    ratio=float(ratio[-1]), values=s.tolist())

    return dict(mean=spectrum(j[:-64]), pair=spectrum(j[-64:]))
