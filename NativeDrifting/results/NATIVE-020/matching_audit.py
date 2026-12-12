"""Post-hoc OT proxy on fixed NATIVE-020 panels. No new draws or training."""
import csv
from io import StringIO
from decompose import OUT, ROOT, folder, io, bc, Panels, CELLS, WEIGHTS, Progress, atomic, np
from scipy.optimize import linear_sum_assignment
from shared_training import bell_success


def probabilities(torch, students, teacher, batch, local, n):
    """Within each consecutive block form the OT table for that task.
    Exact probabilities only. No finite-shot resampling or matching feedback.
    """
    d = 2**n
    a=students.reshape(-1,batch,d*d)
    b=teacher.reshape(-1,batch,d*d)
    if local:
        rel=a.reshape(-1,batch,1,d,d).mH @ b.reshape(-1,1,batch,d,d)
        p=0.
        for site in range(n):
            half = torch.arange(d, device="cuda")
            keep = half[(half & (1<<site)) == 0]
            rest = keep | (1<<site)
            reduced=rel[...,keep[:,None],keep]+rel[...,rest[:,None],rest]
            p=p+reduced.abs().square().sum(dim=(-2,-1))
        return (p/(2*d*n)).clamp(0,1)
    return ((a.conj() @ b.mT)/d).abs().square().clamp(0,1)


def audit():
    spec=io.read(ROOT/bc.cj.SPEC)
    sig=bc.signature(bc.manifest(spec,"cuda"))
    assert sig==io.read(folder/"summary.json")["signature"]
    jobs=bc.cj.build(spec)
    cfg={(j.cell,j.k):j.config for j in jobs if j.rule=="ot"}
    panels=Panels("cuda",spec["panel_id"])
    checked=set()
    rows=[]
    for cap in (262144,2097152):
        with Progress(f"OT proxy {cap}",len(jobs)) as bar:
            for j in jobs:
                rec=io.read(folder/str(cap)/(j.key+".json"))
                row=rec["row"]
                assert bc.signature([sig,j.key,cap,row])==rec["sha256"]
                ids=(j.base,j.cell,j.instance)
                _,local,batch=cfg[j.cell,j.k]
                n=CELLS[j.cell][1]
                w=panels.upload(np.asarray(row["weights"]))
                blocks=[]
                for panel in range(2):
                    a=panels.target(*ids,panel,j.panel)[0]
                    z=panels.design(*ids,j.replica,j.k,panel,j.panel)
                    b=panels.student(z,w,n)
                    arr=probabilities(panels.torch,b,a,batch,local,n).cpu().numpy()
                    if (j.cell,j.k) not in checked:
                        ref=bell_success(b[:batch].cpu().numpy().repeat(batch,axis=0),
                                         np.tile(a[:batch].cpu().numpy(),(batch,1,1)),local)
                        np.testing.assert_allclose(arr[0].ravel(),ref,atol=1e-10,rtol=0)
                        checked.add((j.cell,j.k))
                    blocks.append(arr)
                scores=np.concatenate(blocks)
                assignment=np.array([linear_sum_assignment(-tab)[1] for tab in scores])
                proxy=1-np.take_along_axis(scores,assignment[...,None],axis=2).mean()
                # Probability of zero successful shots across all entries of one row.
                zero=((1-scores)**(32//batch)).prod(axis=2).mean()
                # RMS of the last Adam weight increments over columns, not an
                # estimate of noise. One stored moment per physical angle.
                width=w.shape[1]
                t,rem=divmod(row["updates"],width)
                times=np.full(width,t,dtype=int)
                times[np.array(row["order"])[:rem]]+=1
                assert times.min()>0
                m=np.array(row["first"])/(1-.9**times)
                v=np.array(row["second"])/(1-.999**times)
                rms=np.sqrt(np.mean((j.config[0]*m/(np.sqrt(v)+1e-8))**2))
                rows.append(dict(cap=cap,cell=j.cell,task="%s-%dq"%CELLS[j.cell],k=j.k,teacher_id=j.instance,
                                 replica=j.replica,rule=j.rule,lr=j.config[0],local=int(local),batch=batch,
                                 S=np.mean(row["scores"]),proxy=proxy,zero=zero,rms=rms))
                bar.advance()
        for rule in ("ot","qdm"):
            group=[r for r in rows if r["cap"]==cap and r["rule"]==rule]
            print(cap,rule,{k:float(sum(WEIGHTS[r["cell"]]*r[k] for r in group)/32)
                           for k in ("S","proxy","zero","rms")})
    out=StringIO()
    writer=csv.DictWriter(out,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic(OUT/"matching.csv",out.getvalue().encode())


if __name__=="__main__":
    audit()
