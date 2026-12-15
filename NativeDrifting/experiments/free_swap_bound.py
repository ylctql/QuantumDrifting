"""NATIVE-064: terminal reward operators and adaptive swap histories."""
from free_group_bound import np, sys, json, WEIGHT, PHASE, R, SCALE, BLIND
from itertools import combinations


def support(M):
    e,U = np.linalg.eigh((M+M.conj().T)/2)
    keep = e>1e-12
    return U[:,keep],e[keep]


def herm(M):
    return (M+M.conj().T)/2


def envelope(effects,check):
    M = np.einsum("h,hij->ij",WEIGHT,effects)
    A = np.einsum("h,hij->ij",WEIGHT*np.cos(PHASE),effects)
    B = np.einsum("h,hij->ij",WEIGHT*np.sin(PHASE),effects)
    check(min(0.,np.linalg.eigvalsh(A-.4*M).min()),0.)
    U,e = support(A)
    G = U*np.sqrt(e)
    W = U/np.sqrt(e)
    z,Q = np.linalg.eigh(herm(W.conj().T @ B @ W))
    V = G @ Q
    check((V*z) @ V.conj().T,B)
    check(V @ V.conj().T,A)
    D = herm((V*(np.sqrt(1+z*z)-1)) @ V.conj().T)
    return M,D


def moves(wires,n):
    # A new wire gets its label only when it is first tested.
    d = len(wires)
    for a,b in combinations(range(d),2):
        yield "",a,b
    for a in range(d):
        for b in "TS":
            if wires.count(b)<(n if b=="T" else 2*n):
                yield b,a,d
    for pair in ("TT","TS","SS"):
        new = wires+pair
        if new.count("T")<=n and new.count("S")<=2*n:
            yield pair,d,d+1


def extend(M,k):
    return np.kron(M,np.eye(2**k)) if k else M


def run(n,rng,check):
    rho = np.array([np.array([[1,R*np.exp(-1j*h)],[R*np.exp(1j*h),1]])/2 for h in PHASE])
    teachers = [np.ones((5,1,1))]
    for _ in range(n):
        teachers.append(np.stack([np.kron(x,y) for x,y in zip(teachers[-1],rho)]))
    nodes = [0]*(n+1)
    def visit(K,wires,t):
        nodes[t] += 1
        d = len(wires)
        a = wires.count("T")
        b = d-a
        order = sorted(range(d),key=lambda i:wires[i]=="S")
        effect = K.T @ K
        E = effect.reshape([2]*(2*d)).transpose(order+[i+d for i in order])
        E = E.reshape(2**a,2**b,2**a,2**b)
        H = np.einsum("hji,ipjq->hpq",teachers[a],E)
        M,D = envelope(H,check)
        if nodes[t]<=15 or nodes[t]%31==0:
            v = rng.normal(size=2**b)+1j*rng.normal(size=2**b)
            v /= np.linalg.norm(v)
            prob = (v.conj() @ H @ v).real
            direct = [np.trace(np.kron(x,np.outer(v,v.conj())) @ E.reshape(2**d,2**d)) for x in teachers[a]]
            check(prob,direct)
            z = (WEIGHT*np.exp(1j*PHASE)) @ prob
            check(max(0.,abs(z)-z.real-float((v.conj() @ D @ v).real)),0.)
        if t==n or np.trace(M).real<1e-12:
            return M,D
        cost = 0.
        for add,i,j in moves(wires,n):
            X = extend(K,len(add))
            Y = X.reshape([2]*(d+len(add))+[-1]).swapaxes(i,j).reshape(X.shape)
            results = [visit((X+sign*Y)/2,wires+add,t+1) for sign in (-1,1)]
            bigM = extend(M,add.count("S"))
            check(results[0][0]+results[1][0],bigM)
            other = results[0][1]+results[1][1]-extend(D,add.count("S"))
            U,e = support(bigM)
            W = U/np.sqrt(e)
            extra = float(np.linalg.eigvalsh(herm(W.conj().T @ other @ W)).max())
            check(max(0.,np.linalg.eigvalsh(herm(other-extra*bigM)).max()),0.)
            cost = max(cost,extra)
        return M,D+cost*M
    M,D = visit(np.ones((1,1)),"",0)
    check(M[0,0],1.)
    return dict(n=n,nodes=nodes,gain=float(D[0,0].real*SCALE))


def evaluate(cfg):
    rng = np.random.default_rng(cfg["seed"])
    errors = []
    def check(a,b):
        errors.append(float(np.max(abs(np.asarray(a)-b))))
    rows = []
    for n,coherent in zip(cfg["budgets"],cfg["coherent"]):
        row = run(n,rng,check)
        bound = BLIND-row["gain"]-cfg["margin"]
        rows.append(dict(**row,lower=bound,coherent=coherent,gap=bound-coherent))
    if not np.isfinite(errors).all():
        raise ArithmeticError("nonfinite")
    return dict(rows=rows,checks=len(errors),metrics=dict(max_error=max(errors),
                min_gap=min(row["gap"] for row in rows)))


if __name__ == "__main__":
    job=json.load(sys.stdin)
    if job["cell"]["id"]!="tree":
        raise ValueError("cell")
    print(json.dumps(evaluate(job["settings"]),allow_nan=False))
