"""NATIVE-021: controlled variants of the NATIVE-014/019 QDM training loop."""
import numpy as np

from shared_circuits import Student, circuits, features, rng_for
from shared_training import BudgetEnd, screened_gradient
from graph_reupload import GraphReupload, SuiteDevice


def common_prefix(seed, n, steps):
    """Exact common-gate subsequence of R. R permutes all p sites every sweep."""
    p = 8*n - 2
    mapping = np.full(p, -1, dtype=int)
    keep = np.arange(p) % (4*n-1) >= n
    mapping[keep] = np.arange(6*n-2)
    rng = rng_for(*seed, 4)
    result = []
    for i in range(0, steps, p):
        row = mapping[rng.permutation(p)[:steps-i]]
        result.extend(row[row >= 0].tolist())
    return result


class Control:
    """A is used only to test the adapter against the existing trainer."""
    def __init__(self, n, seed, arm, weights=None):
        self.arm, self.n = arm, n
        self.positions, self.cx = 6*n-2, 4*(n-1)
        r = GraphReupload(n, rng=rng_for(*seed, 19, 1))
        self.p = r.positions
        self.route = r.route[r.bias]
        self.mapping = np.full(self.p, -1, dtype=int)
        self.mapping[r.bias] = np.arange(self.positions)
        start = rng_for(*seed, 4, 1).normal(0, .2, (4,self.positions))
        w = Student("shared", start, n).weights
        if arm in ("A","D"):
            initial = w
        elif arm == "S":
            initial = np.stack((w[0], w[1+self.route, np.arange(self.positions)]))
        elif arm == "H":
            initial = np.stack([r.theta[r.cols[c]] for c in r.bias], axis=1)
        else:
            raise ValueError("Unknown model")
        self.w = initial if weights is None else np.array(weights, dtype=float)
        if self.w.shape != initial.shape or not np.isfinite(self.w).all():
            raise ValueError("Invalid weight matrix")

    def order(self, rng):
        if self.arm != "H":
            return rng.permutation(self.positions)
        order = self.mapping[rng.permutation(self.p)]
        return order[order >= 0]

    def forward(self, z, pos=None):
        x = np.sqrt(3)*(2*z-1)
        if self.arm in ("A","D"):
            jac = (features(z,4) if self.arm == "A" else
                   np.column_stack((np.ones(len(z)), x))/2)
            return jac @ self.w, jac
        scale = np.sqrt(2.) if self.arm == "S" else 1.
        a = (self.w[0] + self.w[1]*x[:,self.route])/scale
        jac = None if pos is None else np.column_stack((np.ones(len(z)),x[:,self.route[pos]]))/scale
        return a, jac

    def draw(self, rng, size):
        return circuits(self.forward(rng.random((size,3)))[0], self.n)


def fit(teacher, seed, config, arm, limits, targets=()):
    """Run once to the largest total budget. Save cuts at completed steps only."""
    rate, local, batch = config
    shots = 32//batch
    model = Control(teacher.n,seed,arm)
    initial = model.w.tolist()
    latent, perm, screen = [rng_for(*seed,k) for k in (3,4,5)]
    pending = sorted(set(limits),reverse=True)
    device = SuiteDevice(teacher,model,(*seed,2),pending[0])
    first, second = np.zeros_like(model.w), np.zeros_like(model.w)
    curve, prefixes, history = {}, {}, []
    sites = set(targets)

    def snapshot(bill):
        return dict(weights=model.w.tolist(), paid=bill, updates=len(history))

    if 0 in sites:
        prefixes["0"] = snapshot(device.bill())
    while pending:
        before = device.bill()
        steps = len(history)
        if steps % model.positions == 0:
            order = model.order(perm)
        pos = order[steps % model.positions]
        a, jac = model.forward(latent.random((batch,3)),pos)
        query = circuits(a,teacher.n)
        delta = np.zeros(model.positions)
        delta[pos] = np.pi/2
        pair = [circuits(a+s*delta,teacher.n) for s in (1,-1)]
        try:
            raw = (screened_gradient(device,0,query,pair,shots,local,screen)
                   - screened_gradient(device,1,query,pair,shots,local,screen))
        except BudgetEnd:
            while pending:
                curve[str(pending.pop())] = snapshot(before)
            break
        paid = sum(device.reads)
        while pending and pending[-1] < paid:
            curve[str(pending.pop())] = snapshot(before)
        grad = jac.T @ raw / batch
        t = steps//model.positions+1
        first[:,pos] = .9*first[:,pos] + .1*grad
        second[:,pos] = .999*second[:,pos] + .001*grad*grad
        model.w[:,pos] += rate*(first[:,pos]/(1-.9**t))/(np.sqrt(second[:,pos]/(1-.999**t))+1e-8)
        history.append(int(pos))
        if len(history) in sites:
            prefixes[str(len(history))] = snapshot(device.bill())
        if pending and pending[-1] == paid:
            curve[str(pending.pop())] = snapshot(device.bill())
    return dict(initial=initial,curve=curve,prefixes=prefixes,order=history,executed=device.bill())
