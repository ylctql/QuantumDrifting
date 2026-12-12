"""Regenerate the C2 report data and verify the two fixed-CX diagrams against actual gates."""
import sys
from pathlib import Path
import subprocess

import c2_structure as study
import numpy as np
from scipy.stats import t
from c2_slope import SlopedC2, YY

io = study.io
SIG = "64b9089798cce07c"
RUN = io.ROOT/"runs/NATIVE-018"/SIG
PARENT = io.ROOT/"runs/NATIVE-016/8acd6560772ab79f"
SPEC = io.read(io.ROOT/"research/protocols/NATIVE-018.json")


def local_check(m):
    spin = np.einsum("bij,bji->b",YY@m.transpose(0,2,1)@YY,m)/4
    return np.abs((spin**2/np.linalg.det(m)).imag)


def diagram(model, u):
    return [(op, int(site), float(np.ravel(v)[0])) for op,site,v in model._gates(u,model.theta)]


def gate_tables(theta):
    u = np.array([[.2,-.4]])
    gate_lists = {}
    for mode in ["compact","direct"]:
        model = SlopedC2(theta, mode=mode)
        same = study.hw.C2(2,"full",theta[:12],mode=mode)
        before = diagram(same,u)
        after = diagram(model,u)
        ops = [(op, i) for op,i,_ in after]
        assert ops == [(op,i) for op,i,_ in before]
        assert ops.count(("cx",0)) == (2 if mode=="compact" else 4)
        assert all(v==1 for op,i,v in after if op=="cx")
        assert model.labels[-1] == "lambda" and len(model.groups)==10
        theta0 = np.r_[theta[:12],0.]
        restored = diagram(SlopedC2(theta0,mode=mode),u)
        np.testing.assert_allclose([v for _,_,v in before],[v for _,_,v in restored],rtol=0,atol=1e-13)
        gate_lists[mode] = [list(gate) for gate in after]
    return gate_lists


def paired(d):
    mean=float(np.mean(d))
    half=float(t.ppf(.975,len(d)-1)*np.std(d,ddof=1)/np.sqrt(len(d)))
    return dict(mean=mean,ci=[mean-half,mean+half],wins=int(sum(d<0)),delta=d.tolist())


def group(rows):
    out={}
    for cap in ("131072","262144"):
        scores={k:np.array([r["scores"][cap][k] for r in rows]) for k in rows[0]["scores"][cap]}
        diffs=[("extra","base"),("base","A"),("extra","A")]
        if cap=="262144":
            diffs.extend([("white_extra","white_base"),("white_base","base"),("white_extra","extra"),
                          ("white_extra","A")])
        out[cap]=dict(means={k:float(v.mean()) for k,v in scores.items()},
                      pairs={a+"-"+b:paired(scores[a]-scores[b]) for a,b in diffs})
    c=rows[0]["cell"]
    target=[]
    for r in rows:
        i=r["instance"]
        teacher=study.p.teacher_for(140333,c,i)
        mats=(teacher.bank if c==0 else np.concatenate(
            [study.target_panel(140333,c,i,262144,b,1024)[0] for b in range(2)]))
        target.extend(local_check(mats))
    out["posthoc_imag_G1"]=dict(median=float(np.median(target)),max=float(max(target)),
                                count=len(target),above_1e_10=int(sum(np.array(target)>1e-10)))
    out["targets"]=[r["stats"]["teacher"] for r in rows]
    out["span"]=float(np.mean([r["span"] for r in out["targets"]]))
    out["omitted"]=float(np.mean([r["omitted"] for r in out["targets"]]))
    for name in ("base","extra","white_base","white_extra"):
        out[name]={k:float(np.mean([v[k] for r in rows for v in r["stats"][name]])) for k in ("w1","span")}
    out["lambda"]=dict(finite_mean_abs=float(np.mean([abs(z["curve"]["262144"]["theta"][-1])
        for r in rows for z in r["finite"]])),white_mean_abs=float(np.mean([abs(r["fits"]["extra"]["theta"][-1]) for r in rows])))
    out["initial"]=float(np.mean([io.read(PARENT/f"c{c}-t{i:03}-r{j}-full.json")["body"]["result"]["initial_panels"]
                                   for i in range(8) for j in range(2)]))
    return out


def main():
    subprocess.run([sys.executable,"-B","-X","utf8","research/run.py","NATIVE-018","--verify"],cwd=io.ROOT,check=True)
    signature=io.digest(io.canonical(io.read(RUN/"manifest.json")))
    assert signature.startswith(SIG) and io.read(RUN/"summary.json")["passed"]
    rows, checks=[],[]
    for cell in SPEC["cells"]:
        receipt=io.read(RUN/("cell-"+cell["id"]+".json"))
        body=receipt["body"]
        assert body["signature"]==signature and receipt["sha256"]==io.digest(io.canonical(body))
        data=body["observation"]
        checks.append(data["metrics"])
        rows.extend(data["results"])
    assert [(r["cell"],r["instance"]) for r in rows]==[(c,i) for c in (5,0) for i in range(8)]
    bills=[]
    for r in rows:
        for i,rec in enumerate(r["finite"]):
            old=io.read(PARENT/f"c{r['cell']}-t{r['instance']:03}-r{i}-full.json")["body"]["result"]
            assert io.digest(io.canonical(old))==r["archived_sha"][i]
            b=rec["executed"]
            assert b["teacher"]+b["student"]==b["inverse"]==262144 and b["max_replay"]<=128
            assert b["student_cx"]==2*(b["student"]+b["inverse"])
            assert b["teacher_cx"]==16*b["teacher"] and b["bell_cx"]==4*b["inverse"]
            assert b["student_rotations"]==16*(b["student"]+b["inverse"])
            for cap,pt in rec["curve"].items():
                assert pt["paid"]["inverse"]<=int(cap) and len(pt["theta"])==13
            bills.append(b)
        for arm in ("base","extra"):
            fit=r["fits"][arm]
            assert min(item["validation"] for item in fit["candidates"])==fit["candidates"][fit["chosen"]]["validation"]
            assert fit["theta"]==fit["candidates"][fit["chosen"]]["theta"]
    accounts={k:sum(b[k] for b in bills) for k in bills[0] if k not in ("handles","max_replay")}
    accounts.update(handles=np.sum([b["handles"] for b in bills],axis=0).tolist(),max_replay=max(b["max_replay"] for b in bills))
    optim={}
    for arm in ("base","extra"):
        logs=[v for r in rows for v in r["fits"][arm]["optimizers"]]
        optim[arm]=dict(converged=sum(v["success"] for v in logs),nfev=sum(v["nfev"] for v in logs),
                        starts=len(logs),max_calls=max(v["nfev"] for v in logs))
    data=dict(signature=signature,split="dev",width=study.WIDTH,checks=checks,accounts=accounts,
              optim=optim,groups={str(c):group([r for r in rows if r["cell"]==c]) for c in (5,0)},
              gates=gate_tables(np.array(rows[0]["finite"][0]["curve"]["262144"]["theta"])))
    io.publish(RUN/"comparison.json",data)
    print("Verified 16 teachers and 32 bills.",accounts,optim)
    for key,g in data["groups"].items():
        print(key,g["lambda"],g["initial"],g["posthoc_imag_G1"])


if __name__=="__main__":
    main()
