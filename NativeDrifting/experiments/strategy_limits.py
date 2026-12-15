"""NATIVE-067. Price a stronger local readout and bound restartable swap trees."""
from free_group_bound import np,sys,json,PHASE,WEIGHT,DIRECTION,R,SCALE,score
from free_swap_bound import moves,extend,herm,support
from spin_program import compress
from streaming_axes import rates,storage,program
from refine_counts import fine


def entropy_tree(n,pair,check):
    rho = np.array([np.array([[1,R*np.exp(-1j*h)],[R*np.exp(1j*h),1]])/2 for h in PHASE[pair]])
    teachers = [np.ones((2,1,1))]
    for _ in range(n):
        teachers.append(np.stack([np.kron(x,y) for x,y in zip(teachers[-1],rho)]))
    count = 0
    def visit(K,wires,depth):
        nonlocal count
        count += 1
        d = len(wires)
        a = wires.count("T")
        b = d-a
        order = sorted(range(d),key=lambda i:wires[i]=="S")
        E = (K.T @ K).reshape([2]*(2*d)).transpose(order+[i+d for i in order])
        E = E.reshape(2**a,2**b,2**a,2**b)
        plus,minus = np.einsum("hji,ipjq->hpq",teachers[a],E)
        M = (plus+minus)/2
        B = (plus-minus)/2
        U,e = support(M)
        G = U*np.sqrt(e)
        W = U/np.sqrt(e)
        z,V = np.linalg.eigh(herm(W.conj().T @ B @ W))
        X = G @ V
        check((X*z) @ X.conj().T,B)
        check(X @ X.conj().T,M)
        # Each KL term can add its zero-mean signed linear correction.
        f = -np.log1p(-abs(z))-abs(z)
        D = herm((X*f) @ X.conj().T)
        if depth==n or len(e)==0:
            return M,D
        cost = 0.
        for add,i,j in moves(wires,n):
            T = extend(K,len(add))
            S = T.reshape([2]*(d+len(add))+[-1]).swapaxes(i,j).reshape(T.shape)
            x,y = [visit((T+sign*S)/2,wires+add,depth+1) for sign in (-1,1)]
            w = add.count("S")
            big = extend(M,w)
            check(x[0]+y[0],big)
            net = x[1]+y[1]-extend(D,w)
            W1 = extend(W,w)
            bound = float(np.linalg.eigvalsh(herm(W1.conj().T @ net @ W1)).max())
            check(max(0.,np.linalg.eigvalsh(herm(net-bound*big)).max()),0.)
            cost = max(cost,bound)
        return M,D+cost*M
    _,D = visit(np.ones((1,1)),"",0)
    return dict(n=n,count=count,upper=float(D[0,0].real/n))


def paired(law,check):
    prior = WEIGHT*DIRECTION
    util = 0.
    field = np.zeros(5)
    prob = np.zeros(5)
    for i in range(0,law.shape[1],128):
        block = (law[:,i:i+128,None]*law[:,None,:]).reshape(5,-1)
        v = prior @ block
        util += np.abs(v).sum()
        field += block @ np.angle(v)
        prob += block.sum(axis=1)
    check(prob,1.)
    return dict(risk=float(SCALE*(1-util)),mean=field.tolist(),
                witness=float(abs(field[2]-(field[3]+field[4])/2)))


def evaluate(cfg):
    errors = []
    def check(a,b):
        errors.append(float(np.max(abs(np.asarray(a)-b))))
    b = cfg["b"]
    mem = storage(b,cfg["peak"],check)
    c,_ = program(b,check)
    data = []
    for angle in cfg["angles"]:
        _,raw,_,local = fine(b,angle,c,check)
        compact,_,_ = compress(local,64)
        entries = {}
        for name,law in [("full",raw),("group72",local),("group64",compact)]:
            check(law.sum(axis=1),1.)
            rate = rates(law,b)
            entries[name] = {**rate,"one":score(law),"two":paired(law,check)}
        data.append(dict(angle=angle,**entries))
    def best(key):
        return max(x[key]["rate"] for x in data)
    oracle = float(-np.log(1-(1-np.sqrt(1-R*R))*np.sin(np.pi/30)**2))
    check(max(0,best("full")-oracle),0.)
    check(max(0,mem["direction"]+6-b,3+5+4-b,mem["teacher"]+8+5-cfg["peak"]),0)
    trees = [entropy_tree(n,cfg["pair"],check) for n in cfg["tree"]]
    tree = max(x["upper"] for x in trees)+cfg["margin"]
    ratio = oracle/best("group64")-1
    dimensions = []
    for n in range(15,121):
        K = (n//2+1)*((n+1)//2+1)
        mult = K*(n+1)**2
        check(max(0,mult-2**n),0)
        if n in (15,16,30,60,120):
            dimensions.append([n,mult,(mult-1).bit_length()])
    if not np.isfinite(errors).all():
        raise ArithmeticError("nonfinite")
    return dict(checks=len(errors),rows=data,trees=trees,oracle=oracle,ratio=float(ratio),
                dimensions=dimensions,metrics=dict(max_error=max(errors),
                    group_gap=best("full")-best("group64"),tree_gap=best("full")-tree))


if __name__ == "__main__":
    job=json.load(sys.stdin)
    if job["cell"]["id"]!="limits":
        raise ValueError("cell")
    print(json.dumps(evaluate(job["settings"]),allow_nan=False))
