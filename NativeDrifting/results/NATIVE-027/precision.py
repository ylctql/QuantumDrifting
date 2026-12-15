"""Post-hoc reference precision audit. No new measurements or optimization."""
from pathlib import Path
import sys
import multiprocessing as mp

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parents[1]/"research"))
import frozen_field as f
import numpy as np
from curve_progress import Progress

RUN=f.ROOT/"260a5cfc2b87fda8"
TAG=f.io.read(RUN/"status.json")["signature"]
SEED=270737
BANK=2048


def compute(key):
    n,i=key
    seed,p,q,ws=f.scenario(n,i,"seed")
    saved=f.load(RUN,TAG,key)[1]
    q.weights=ws[1]
    refs=[]
    for j,b in enumerate(saved["blocks"]):
        x=q.design(f.rng_for(*seed,24,j),8)
        refs.append([[f.reference(x,q,src.draw(f.rng_for(SEED,n,i,j,h,r),len(x)*BANK),n,b["col"])
                      for r,src in enumerate((p,q))] for h in range(2)])
    refs=np.asarray(refs)
    p1,q1=refs.mean(axis=1).transpose(1,0,2)
    deriv=np.asarray([v["deriv"] for v in saved["blocks"]])
    power=lambda g:float(np.sum(g*g))
    return dict(n=n,i=i,ratio=(power(p1)/power(q1))**.5,
                concord=[float(2*(refs[:,0,z]*refs[:,1,z]).sum()/power(refs[:,:,z])) for z in range(2)],
                cancel=float(2*(p1*q1).sum()/(power(p1)+power(q1))),
                projections=(np.einsum("ijk,ik->j",deriv,p1-q1)/8).tolist(),refs=refs.tolist())


def main():
    keys=[(n,i) for i in range(24) for n in (8,6)]
    root=OUT/"precision"
    root.mkdir(exist_ok=True)
    def path(k):
        return root/("n%02d-t%02d.json"%k)
    tag=f.io.digest(Path(__file__).read_bytes())
    todo=[k for k in keys if not path(k).exists()]
    with Progress("FP64 reference",len(keys),len(keys)-len(todo)) as bar:
        if todo:
            with mp.get_context("spawn").Pool(16,initializer=f.base.init_worker) as pool:
                it=pool.imap_unordered(compute,todo)
                while True:
                    try:
                        row=it.next(.4)
                    except mp.TimeoutError:
                        bar.show()
                        continue
                    except StopIteration:
                        break
                    f.io.publish(path((row["n"],row["i"])),dict(tag=tag,row=row,hash=f.io.digest(f.io.canonical(row))))
                    bar.advance()
    cells={}
    boots={}
    for n in (6,8):
        rows=[]
        for i in range(24):
            a=f.io.read(path((n,i)))
            assert a["tag"]==tag and a["hash"]==f.io.digest(f.io.canonical(a["row"]))
            r=a["row"]
            assert (r["n"],r["i"])==(n,i)
            rows.append(r)
        ix=f.rng_for(SEED,n,95).integers(24,size=(4000,24))
        vals=np.array([v["ratio"] for v in rows])
        boots[n]=np.median(vals[ix],axis=1)
        cells[str(n)]=dict(ratio=float(np.median(vals)),concord=np.mean([v["concord"] for v in rows],0).tolist(),
            cancellation=float(np.median([v["cancel"] for v in rows])),
            median_projection=(np.median([v["projections"] for v in rows],axis=0)).tolist())
    result=dict(parent=TAG,tag=tag,seed=SEED,bank=BANK,terminal=cells,
                ratio=[cells["8"]["ratio"]/cells["6"]["ratio"],*np.percentile(boots[8]/boots[6],[2.5,97.5]).tolist()])
    f.io.publish(OUT/"sensitivity.json",result)
    print(result)


if __name__=="__main__":
    main()
