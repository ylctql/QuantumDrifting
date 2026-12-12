"""NATIVE-018: one additional slope, two fixed CX gates and isolated oracle diagnostics."""
import numpy as np
from scipy.optimize import minimize
import c2_hardware as hw
from c2 import rx, kron_batch, quadrature
from shared_circuits import rng_for, spins, layer
from shared_training import BudgetEnd, screened_gradient

K = .25
Z = spins(2)
ZZ = Z.prod(axis=1)
Y = np.array([[0, -1j], [1j, 0]])
YY = np.kron(Y, Y)
X = np.array([[0., 1.], [1., 0.]])
XXI = (np.kron(X, np.eye(2)), np.kron(np.eye(2), X))


def invariant(mats):
    return np.abs(np.einsum("bij,bji->b", YY @ mats.transpose(0,2,1) @ YY, mats))/4


def predicted(u, t):
    g = t[10] + (t[12]*u[:,0] if len(t)==13 else 0.)
    return np.abs(np.cos(g)*np.cos(t[11])-np.sin(g)*np.sin(t[11])*np.prod(np.cos(K*u), axis=1))


def encode(u):
    x = K*u
    c, s = np.cos(x.T/2), np.sin(x.T/2)
    ry = kron_batch(np.stack((c, -s, s, c), axis=-1).reshape(2, len(u), 2, 2))
    return u, ry, np.exp(-.5j*(x@Z.T))


def forward(data, t, tape=False):
    """Fast simulator of the unitary before exact compilation, in NATIVE-016 label order."""
    u, ry, phase = data
    g = t[10] + (t[12]*u[:, :1] if len(t)==13 else np.zeros((1,1)))
    b = np.exp(-.5j*(Z @ t[2:4] + g*ZZ))
    h = np.exp(-.5j*t[11]*ZZ)
    end = np.exp(-.5j*((t[6:10:2] + t[7:10:2]*u) @ Z.T))
    a = rx(t[:2])*phase[:,None,:]
    first = b[:,:,None]*a
    middle = h[:,None]*ry
    second = middle @ first
    c = rx(t[4:6])
    out = end[:,:,None]*(c @ second)
    if not tape:
        return out

    def pullback(gradient):
        # dL = Re Tr(gradient^dagger dU). Pull back through the six physical layers.
        v = np.empty(len(t))
        def dot(p, q):
            return .5*(np.conj(p)*q).imag
        end_grad = dot(gradient, out).sum(axis=2) @ Z
        v[6:10:2] = end_grad.sum(axis=0)
        v[7:10:2] = (end_grad*u).sum(axis=0)
        grad = gradient*end.conj()[:,:,None]
        for i, op in enumerate(XXI):
            v[4+i] = dot(grad, (op @ c) @ second).sum()
        grad = c.conj().T @ grad
        v[11] = dot(grad, second).sum(axis=(0,2)) @ ZZ
        grad = middle.conj().transpose(0,2,1) @ grad
        r = dot(grad, first).sum(axis=2)
        v[2:4] = r.sum(axis=0) @ Z
        v[10] = (r @ ZZ).sum()
        if len(t) == 13:
            v[12] = (r @ ZZ) @ u[:,0]
        grad = grad*b.conj()[:,:,None]
        for i, op in enumerate(XXI):
            v[i] = dot(grad, op @ a).sum()
        return v
    return out, pullback


class SlopedC2(hw.C2):
    """g0 is the RZ angle between the first CX pair in direct mode."""
    def __init__(self, theta, *, mode="compact"):
        if len(theta) != 13 or not np.all(np.isfinite(theta)):
            raise ValueError("Expected 12 finite C2 parameters and one slope")
        super().__init__(2, "full", theta[:12], K, mode=mode)
        self.theta = np.array(theta, dtype=float)
        self.labels += ("lambda",)
        self.groups = tuple(("g0","lambda") if g==("g0",) else g for g in self.groups)
        if mode == "direct":
            self.fused += 1

    def _gates(self, u, theta, shift_site=None, shift=0.):
        values = list(theta)
        if len(theta)==13:
            values[10] = theta[10] + theta[12]*u[:,0]
        yield from super()._gates(u, values, shift_site, shift)

    def encode(self, u):
        return encode(super().encode(u)[0])

    def evaluate(self, encoded, theta, shift_site=None, shift=0.):
        if shift_site is not None:
            theta = theta.copy()
            theta[6+2*shift_site] += shift
        return forward(encoded, theta)

    def shifted(self, encoded, pos):
        columns, jac, pair = super().shifted(encoded, pos)
        if self.groups[pos][0] == "g0":
            jac[:,1] = encoded[0][:,0]
        return columns, jac, pair


def train(teacher, seed, initial, caps):
    """NATIVE-016 global Bell/Adam schedule, with both slopes updated per query."""
    model = SlopedC2(np.r_[initial,0.])
    device = hw.FixedDevice(teacher, model, (*seed,2), caps[-1])
    rng, perm, reject = [rng_for(*seed,i) for i in (3,4,5)]
    width = len(model.groups)
    first, second = np.zeros(13), np.zeros(13)
    steps, path = 0, {}
    def save(bill):
        path[str(caps[len(path)])] = dict(theta=model.theta.tolist(), paid=bill, updates=steps)
    while len(path)<len(caps):
        before = device.bill()
        if steps % width == 0:
            order = perm.permutation(width)
        x = model.encode(model.latent(rng, 8))
        readers = model.evaluate(x, model.theta)
        cols, jac, pair = model.shifted(x, order[steps%width])
        try:
            diff = (screened_gradient(device,0,readers,pair,4,False,reject)
                    -screened_gradient(device,1,readers,pair,4,False,reject))
        except BudgetEnd:
            while len(path)<len(caps):
                save(before)
            break
        used = sum(device.reads)
        while len(path)<len(caps) and caps[len(path)]<used:
            save(before)
        g = diff @ jac/8
        first[cols] = .9*first[cols]+.1*g
        second[cols] = .999*second[cols]+.001*g*g
        step = steps//width+1
        model.theta[cols] += .03*(first[cols]/(1-.9**step))/(np.sqrt(second[cols]/(1-.999**step))+1e-8)
        steps += 1
        if len(path)<len(caps) and caps[len(path)] == used:
            save(device.bill())
    bill = device.bill()
    if bill["inverse"] != caps[-1] or bill["teacher"]+bill["student"] != bill["inverse"] or bill["max_replay"]>128:
        raise ValueError("Unbalanced bill")
    return dict(curve=path, executed=bill)


def target_grid(teacher, order):
    if teacher.bank is not None:
        return teacher.bank, teacher.mass
    u, w = quadrature(2, order)
    x,y = u.T
    angles = teacher.bias + np.column_stack((.6*x,.5*y,.25*x*y)) @ teacher.signs
    return np.linalg.matrix_power(layer(angles/8,2),8), w


def objective(teacher, nq, np_, smooth):
    """Weighted energy numerator, including the diagonal. Same constant omitted for both arms."""
    p, wp = target_grid(teacher,np_)
    p = p.reshape(len(p),16)/2
    grid, w = quadrature(2,nq)
    x = encode(grid)
    def loss(theta):
        m, back = forward(x,theta,True)
        q = m.reshape(len(w),16)/2
        inner, cross = q @ q.conj().T, q @ p.conj().T
        dqq, dqp = [np.sqrt(np.maximum(0.,1.-abs(z)**2)+smooth) for z in (inner,cross)]
        # Remove self terms in the pullback: the unit-norm diagonal is constant.
        np.fill_diagonal(dqq,np.sqrt(smooth))
        np.fill_diagonal(inner,0.)
        val = w @ (2*(dqp@wp)-dqq@w)
        grad = w[:,None]*((inner/dqq*w)@q - (cross/dqp*wp)@p)
        return float(val), back(grad.reshape(m.shape))
    return loss


def oracle(teacher, starts, settings):
    loss = objective(teacher,settings["student_order"],settings["teacher_order"],settings["smooth"])
    valid = objective(teacher,settings["validation_order"],settings["validation_order"],settings["smooth"])
    bounds = [(-np.pi,np.pi) if i in (7,9,12) else (-2*np.pi,2*np.pi) for i in range(len(starts[0]))]
    candidates, logs = [], []
    for theta in starts:
        x = np.clip(theta,*np.array(bounds).T)
        res = minimize(loss,x,jac=True,method="L-BFGS-B",bounds=bounds,
                       options=dict(maxiter=settings["maxiter"],maxfun=settings["maxfun"],ftol=1e-12,gtol=1e-8))
        logs.append(dict(nit=res.nit,nfev=res.nfev,success=bool(res.success),status=int(res.status),message=str(res.message)))
        for point in (x,res.x):
            candidates.append(dict(theta=point.tolist(), validation=valid(point)[0]))
    best = min(range(len(candidates)),key=lambda i:candidates[i]["validation"])
    return dict(chosen=best,theta=candidates[best]["theta"],candidates=candidates,optimizers=logs)
