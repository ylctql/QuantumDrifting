"""Cost and variance of a single tangential component before the six-state update."""
import json
import sys
import numpy as np

import benchmark_collisions as b
from collision_sampling import Bill
from collision_training import METHODS, accounts, calibration, check_accounts
from suite_sources import octahedron


def evaluate(s,cell):
    degrees = 22.5 if cell["task"]=="six22" else 45
    p,q = octahedron(),octahedron(degrees)
    # Eigenvector v of the local frame points along decreasing azimuth.
    angle = np.deg2rad(degrees)
    v = np.array([1j,-1j*np.exp(1j*angle)])/np.sqrt(2)
    x = q[0]
    a = np.outer(v,x.conj())+np.outer(x,v.conj())
    def mixture(pool):
        weights = np.exp(s["bandwidth"]*(abs(pool.conj()@x)**2-1))
        return np.average(b.projector(pool),axis=0,weights=weights)
    truth = float(np.trace(a@(mixture(p)-mixture(q))).real)
    shots = 8192
    x,v = np.tile(x,(shots,1)),np.tile(v,(shots,1))
    result = {"direct_oracle":truth,"shots_per_arm":shots,"arms":{}}
    for m,stream in zip(METHODS,np.random.SeedSequence([cell["seed"],78159]).spawn(3)):
        rng = np.random.default_rng(stream)
        pb,qb = Bill(),Bill()
        if m=="serial":
            rho = b.projector(x)
            for sign,source,bill in ((1,p,pb),(-1,q,qb)):
                for phase in (-1,1):
                    anchor = b.accepted(source,x,rng,s["bandwidth"],bill)
                    rho = b.collision(rho,x,anchor,phase,-phase*sign*s["serial_angle"])
            multiplier = calibration(s)[m]
        else:
            sign = rng.choice([-1,1],shots)
            anchor = np.empty_like(x)
            for side,source,bill in ((1,p,pb),(-1,q,qb)):
                mask = sign==side
                anchor[mask] = b.accepted(source,x[mask],rng,s["bandwidth"],bill)
            if m=="direct":
                rho,multiplier = b.projector(anchor),2*sign
            else:
                phase = rng.choice([-1,1],shots)
                rho = b.collision(b.projector(x),x,anchor,phase,-phase*sign*s["single_angle"])
                multiplier = calibration(s)[m]
        values = multiplier*b.measure_tangent(rho,x,v,rng)
        bill = accounts(m,shots,pb,qb)
        if not check_accounts(m,bill):
            raise ValueError("Frozen-readout accounting failed")
        result["arms"][m] = {"estimate":float(values.mean()),"variance_per_shot":float(values.var(ddof=1)),
                             "train":bill}
    return result


if __name__ == "__main__":
    from suite_cell import evaluate as train
    r=json.load(sys.stdin)
    out = train(r["settings"],r["cell"])
    out["frozen_measurements"] = evaluate(r["settings"],r["cell"])
    print(json.dumps(out,allow_nan=False))
