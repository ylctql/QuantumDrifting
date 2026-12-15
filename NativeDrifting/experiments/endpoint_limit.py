"""NATIVE-068: the limiting field can be a positive combination of kernel gradients."""
from free_group_bound import np,json,sys,PHASE,WEIGHT,SCALE,pi
from history_kernel_test import harmonics
from itertools import combinations


def evaluate(cfg):
    errors = []
    def check(x,y):
        errors.append(float(np.max(np.abs(np.asarray(x)-y))))
    h = PHASE[[0,1,3]]
    table = np.column_stack([harmonics(k,h) for k in range(1,cfg["max_order"]+1)])
    solution = None
    for n in range(3,cfg["max_order"]+1):
        for a,b in combinations(range(1,n),2):
            orders = np.array([a,b,n])
            mat = table[:,orders-1]
            if np.linalg.cond(mat)>1e9:
                continue
            weights = np.linalg.solve(mat,h)
            if min(weights)>1.e-10 and max(abs(mat @ weights-h))<=1e-10:
                solution = orders,weights
                break
        if solution is not None:
            break
    if solution is None:
        return dict(metrics=dict(fit=1.,min_witness=0.,max_error=0.))
    orders,weights = solution
    x = np.cos(PHASE)
    gram = np.zeros((5,5))
    predicted = np.zeros(5)
    for k,w in zip(orders,weights):
        poly = np.polynomial.Legendre.basis(int(k))
        predicted += w*np.sin(PHASE)*poly.deriv()(x)
        gram += w*poly(np.cos(PHASE[:,None]-PHASE[None,:]))
    check(min(0.,np.linalg.eigvalsh(gram).min()),0.)
    check(predicted,PHASE)
    q = np.array([0.,0.,-1.,.5,.5])
    denom = float(np.sum(q*q/WEIGHT))
    limit = pi+max(abs(PHASE))
    cost = SCALE*(1-np.cos(limit))/limit**2
    check(denom,15.)
    rows = []
    for r in cfg["records"]:
        field = np.asarray(r["mean"])
        witness = abs(q @ field)
        distance = np.sum(WEIGHT*(field-PHASE)**2)
        check(max(0.,distance*cost-r["risk"]),0.)
        check(max(0.,witness**2-denom*distance),0.)
        rows.append(dict(name=r["name"],n=r["n"],witness=float(witness),
                         forced_loss=float(.5*cost*witness**2/denom),
                         weighted_error=float(np.sqrt(distance))))
    return dict(orders=orders.tolist(),weights=weights.tolist(),predicted=predicted.tolist(),
                cost=float(cost),checks=len(errors),rows=rows,metrics=dict(max_error=max(errors),
                fit=float(max(abs(predicted-PHASE))),min_witness=min(r["witness"] for r in rows)))


if __name__ == "__main__":
    job=json.load(sys.stdin)
    if job["cell"]["id"]!="mirror":
        raise ValueError("cell")
    print(json.dumps(evaluate(job["settings"]),allow_nan=False))
