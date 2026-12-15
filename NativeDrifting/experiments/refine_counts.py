"""NATIVE-066: a coherent refinement of the public-randomized direction count."""
from streaming_axes import (np,sys,json,PHASE,R,WEIGHT,DIRECTION,SCALE,grouped,program,
                            repeated,score,rates,storage)
from free_group_bound import diagonal


def fine(b,deg,c,check):
    # Conditional on j,L, the rows of V are the magnetic count effects.
    z = R*np.cos(PHASE-np.deg2rad(deg))
    full,labels = [],[]
    for k in range(b%2,b+1,2):
        p = diagonal(b,k,z)
        j = k/2
        for t in range(b%2,2*b+k+1,2):
            L = t/2
            if abs(j-L)>b:
                continue
            i = np.arange(k+1)
            i = i[abs(i-j)<=L]
            u = i-j
            mat = np.diag(j*(j+1)+L*(L+1)-2*u*u)
            off = np.sqrt(((j-u)*(j+u+1)*(L-u)*(L+u+1))[:-1])
            val,U = np.linalg.eigh(mat+np.diag(off,1)+np.diag(off,-1))
            ell = np.arange(int(abs(j-L)),int(j+L)+1)
            check(val,ell*(ell+1))
            V = U[:,ell<=b]
            ell = ell[ell<=b]
            check(V.T @ V,np.eye(len(ell)))
            a = c[ell]*np.sqrt((t+1)/(2*ell+1))
            amp = (V*a) @ V.T
            full.append(p[:,i] @ (amp*amp))
            labels.extend((k,t,int(x)+(b-k)//2) for x in i)
    law = np.hstack(full)
    keys = np.asarray(labels)
    count = np.stack([law[:,keys[:,2]==i].sum(axis=1) for i in range(b+1)],axis=1)
    check(count,grouped(b,deg,c,check))
    check(law.sum(axis=1),1.)
    if np.min(law)<=0:
        raise ArithmeticError("null support")
    jk = sorted(set((k,n) for k,t,n in labels))
    group_j = np.stack([law[:,(keys[:,0]==k)&(keys[:,2]==n)].sum(axis=1) for k,n in jk],axis=1)
    return count,law,keys,group_j


def split(count,law,keys):
    best = None
    h_order = np.argsort(PHASE)
    low,high = h_order[0],h_order[-1]
    for n in range(count.shape[1]):
        rows = np.flatnonzero(keys[:,2]==n)
        order = rows[np.argsort(law[high,rows]/law[low,rows])]
        sums = np.cumsum(law[:,order],axis=1)
        for t in range(1,len(order)):
            part = sums[:,t-1]
            conditional = part/count[:,n]
            dif = np.diff(conditional[h_order])
            slope = max(dif.min(),-dif.max())
            if slope<=1.e-10:
                continue
            out = np.column_stack([count,part])
            out[:,n] -= part
            gain = score(count)["risk"]-score(out)["risk"]
            if best is None or gain>best["gain"]:
                best = dict(gain=float(gain),slope=float(slope),conditional=conditional.tolist(),
                            count=n,tags=keys[order[:t],:2].tolist(),law=out.tolist())
    if best is None:
        raise ArithmeticError("no ordered split")
    return best


def evaluate(cfg):
    errors = []
    def check(x,y):
        errors.append(float(np.max(abs(np.asarray(x)-y))))
    b = cfg["b"]
    store = storage(b,cfg["peak"],check)
    c,_ = program(b,check)
    base,extra,designs = [],[],[]
    for angle in cfg["angles"]:
        group,joint,keys,group_j = fine(b,angle,c,check)
        chosen = split(group,joint,keys)
        out = np.array(chosen["law"])
        n = chosen["count"]
        check(out.sum(axis=1),1.)
        check(out[:,n]+out[:,-1],group[:,n])
        base.append(group)
        extra.append(out)
        channels = {"group":group,"plus":out,"all":joint,"group_j":group_j}
        designs.append(dict(angle=angle,**chosen,
            sizes={key:p.shape[1] for key,p in channels.items()},
            rates_table={key:rates(p,b) for key,p in channels.items()},
            one={key:score(p)["risk"] for key,p in channels.items()}))
    records = []
    for i in range(1,cfg["blocks"]+1):
        cand = {}
        for name,laws in (("group",base),("plus",extra)):
            items = repeated(np.stack(laws),i,cfg["chunk"],check)
            cand[name] = [dict(angle=ang,**item) for ang,item in zip(cfg["angles"],items)]
        ref = min(cand["group"],key=lambda item:item["risk"])
        our = min(cand["plus"],key=lambda item:item["risk"])
        records.append(dict(n=i*b,base=ref,plus=our,gain=ref["risk"]-our["risk"],all=cand))
    if not np.isfinite(errors).all():
        raise ArithmeticError("nonfinite")
    return dict(checks=len(errors),storage=store,designs=designs,rows=records,
                metrics=dict(max_error=max(errors),min_gain=min(r["gain"] for r in records),
                    min_slope=min(x["slope"] for x in designs),
                    min_witness=min(r["plus"]["witness"] for r in records)))


if __name__ == "__main__":
    job=json.load(sys.stdin)
    if job["cell"]["id"]!="refinement":
        raise ValueError("cell")
    print(json.dumps(evaluate(job["settings"]),allow_nan=False))
