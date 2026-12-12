"""NATIVE-022. Two physical coefficients per rotation, fixed input directions."""
import numpy as np

from graph_reupload import SuiteDevice
from reupload_controls import Control
from shared_circuits import circuits, rng_for
from shared_training import BudgetEnd, screened_gradient

DIRECTIONS = np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]]) / np.sqrt(3.)


def uniformize(u):
    """CDF of the sum of three independent U[-1,1] variables, rescaled."""
    # Symmetry avoids cancellation in the outer tails.
    s = np.clip((3.-abs(u))/2, 0., 1.5)
    cdf_lower = (s**3 - 3*np.maximum(0., s-1.)**3)/6
    return np.sign(u)*np.sqrt(3.)*(1.-2*cdf_lower)


class Projection(Control):
    def __init__(self, n, seed, arm, weights=None):
        if arm not in ("T","I","H","P","U"):
            raise ValueError("Unknown projection arm")
        # Inherit Control's layout, draw(), and exact seeded access order.
        super().__init__(n, seed, "S" if arm=="T" else "H", weights)
        if arm=="T" and weights is None:
            self.w /= np.sqrt(2.)
        if arm=="I":
            self.arm = "S"  # order only: the coefficients came from H
        self.variant = arm
        self.indices = np.array([(i+k+2*layer) % 4 for layer in range(2)
                                 for k in range(3) for i in range(n-int(k==2))])

    def forward(self, z, pos=None):
        x = np.sqrt(3.)*(2*z-1)
        if self.variant in ("P", "U"):
            u = x @ DIRECTIONS.T
            if self.variant=="U":
                u = uniformize(u)
            features = u[:,self.indices]
        else:
            features = x[:,self.route]
        jac = None if pos is None else np.column_stack((np.ones(len(z)),features[:,pos]))
        return self.w[0]+self.w[1]*features, jac


def fit(teacher, seed, config, arm, limits):
    """Same physical shifts and per-site Adam as frozen 021, checked on H."""
    rate, local, batch = config
    model = Projection(teacher.n,seed,arm)
    result = dict(initial=model.w.tolist(),order=[],curve={})
    pending = sorted(set(limits), reverse=True)
    device = SuiteDevice(teacher,model,(*seed,2),pending[0])
    latent,perm,screen = [rng_for(*seed,k) for k in (3,4,5)]
    first,second = np.zeros_like(model.w),np.zeros_like(model.w)

    def record(paid):
        result["curve"][str(pending.pop())] = dict(weights=model.w.tolist(),paid=paid,
                                                   updates=len(result["order"]))

    while pending:
        before = device.bill()
        step = len(result["order"])
        sweep, offset = divmod(step, model.positions)
        if not offset:
            order = model.order(perm)
        pos = order[offset]
        a,jac = model.forward(latent.random((batch,3)),pos)
        query = circuits(a,teacher.n)
        delta = np.zeros(model.positions)
        delta[pos] = np.pi/2
        pair = [circuits(a+s*delta,teacher.n) for s in (1,-1)]
        try:
            raw = (screened_gradient(device,0,query,pair,32//batch,local,screen)
                   - screened_gradient(device,1,query,pair,32//batch,local,screen))
        except BudgetEnd:
            while pending:
                record(before)
            break
        used = sum(device.reads)
        while pending and pending[-1]<used:
            record(before)
        g = jac.T @ raw / batch
        t = sweep+1
        first[:,pos] = .9*first[:,pos]+.1*g
        second[:,pos] = .999*second[:,pos]+.001*g*g
        model.w[:,pos] += rate*(first[:,pos]/(1-.9**t))/(np.sqrt(second[:,pos]/(1-.999**t))+1e-8)
        result["order"].append(int(pos))
        if pending and pending[-1]==used:
            record(device.bill())
    result["executed"] = device.bill()
    return result
