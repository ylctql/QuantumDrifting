"""Teacher-level estimates and fixed bootstrap for NATIVE-027."""
import numpy as np
from scaling_analysis import pooled


def inner(x,y):
    return (x*y).sum(axis=-1)


def statistics(s):
    def array(name):
        return np.asarray([v[name] for v in s["blocks"]])
    p,q=[array("ref")[:,:,j] for j in range(2)]
    a,b=[array("finite")[:,:,j] for j in range(2)]
    deriv=array("deriv")
    r={}
    for label in ("A","B","C","T","R"):
        r[label]=float(np.mean([v[label] for v in s["panels"]]))
    r["CA"]=float(np.mean([v["C"]/v["A"] for v in s["panels"]]))
    r["necessary"]=bool(all(2*v["C"]>=v["A"]-.1*s["unit"] for v in s["panels"]))
    for j,(hits,count) in enumerate(s["shifts"]):
        r["PQ"[j]+"_shift"]=hits/count
    for key,h,g in (("P",p,a),("Q",q,b),("net",p-q,a-b)):
        ref=h.mean(1)
        mean=g.mean(1)
        noise=g.var(axis=1,ddof=1).sum(-1).mean()
        r[key+"_zero"]=float(np.mean(inner(g,g)==0))
        r[key+"_power"]=float(inner(ref,ref).mean())
        r[key+"_cross"]=float(inner(h[:,0],h[:,1]).mean())
        r[key+"_noise"]=float(noise)
        r[key+"_signal"]=float(inner(mean,mean).mean()-noise/g.shape[1])
        r[key+"_concord"]=float(2*r[key+"_cross"]/inner(h,h).sum(axis=1).mean())
        for j,label in enumerate(("C","negT")):
            r[key+"_"+label]=float(inner(ref,deriv[:,j]).mean())
            r[key+"_finite_"+label]=float(inner(mean,deriv[:,j]).mean())
        r[key+"_proj"]=float(inner(g,ref[:,None,:]).mean())
        r[key+"_agree"]=float(np.mean(inner(g,ref[:,None,:])>0))
        r[key+"_opposed"]=float(np.mean(inner(g,ref[:,None,:])<0))
    for j in range(2):
        r["ratio"+str(j)]=float(np.sqrt(inner(p[:,j],p[:,j]).mean()/inner(q[:,j],q[:,j]).mean()))
    r["ratio"]=(r["P_power"]/r["Q_power"])**.5
    r["cancel"]=1-r["net_power"]/(r["P_power"]+r["Q_power"])
    return r


def summarize(rows,spec,units):
    sizes=spec["sizes"]
    res=dict(sizes={},budget=pooled([s["bill"] for both in rows.values() for s in both]))
    draws={}
    for n in sizes:
        rng=np.random.default_rng([spec["bootstrap_seed"],n])
        ix=rng.integers(24,size=(spec["bootstrap"],24))
        def summary(v,median=False):
            fun=np.median if median else np.mean
            return [float(fun(v)),*np.percentile(fun(v[ix],axis=1),[2.5,97.5]).tolist()]
        stage=[]
        for k in range(2):
            stats=[]
            for i in range(24):
                rec=rows[(n,i)][k]
                stats.append(statistics(dict(rec,unit=units[str(n)])))
            a={key:np.array([r[key] for r in stats],float) for key in stats[0]}
            stage.append(a)
        cell={}
        for k,vals in enumerate(stage):
            agg=dict(means={key:summary(v) for key,v in vals.items()},
                     medians={key:summary(v,True) for key,v in vals.items()})
            for side in ("P","Q","net"):
                for num in ("power","signal"):
                    x,y=vals[side+"_"+num],vals[side+"_noise"]
                    ratio=np.mean(x[ix],axis=1)/np.mean(y[ix],axis=1)
                    agg[side+"_snr_"+num]=[float(x.mean()/y.mean()),*np.percentile(ratio,[2.5,97.5]).tolist()]
            agg["budget"]=pooled([rows[(n,i)][k]["bill"] for i in range(24)])
            cell[("early","late")[k]]=agg
        cell["paired"]={key:dict(delta=summary(stage[1][key]-stage[0][key]),
                         down=int((stage[1][key]<stage[0][key]).sum())) for key in stage[0]}
        res["sizes"][str(n)]=cell
        draws[n]=np.median(stage[1]["ratio"][ix],axis=1)
    def quot(key):
        return res["sizes"]["8"]["late"]["medians"][key][0]/res["sizes"]["6"]["late"]["medians"][key][0]
    m=quot("ratio")
    lo,hi=np.percentile(draws[8]/draws[6],[2.5,97.5]).tolist()
    halves=[quot("ratio0"),quot("ratio1")]
    decision=("supported" if m<=.25 and hi<1 and max(halves)<1 else
              "unsupported" if lo>.25 else "inconclusive")
    res.update(decision=decision,ratio=[m,lo,hi],half_ratio=halves,
               replicated=res["sizes"]["8"]["paired"]["C"]["down"]>=18)
    if res["budget"]["inverse"]>96*2*spec["budget"]:
        raise ValueError("Exceeded frozen diagnostic budget")
    return res
