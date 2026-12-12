"""Post-hoc accounting. Read and audit both signed archives without training."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"research"))
import reupload_suite as suite
from statistics import mean

io = suite.io


def main():
    jobs,manifest = suite.inputs()
    sig = io.digest(io.canonical(manifest))
    assert sig.startswith("b80ef4a0caa2d7e5")
    folder = ROOT/"runs/NATIVE-019"/sig[:16]
    old = ROOT/"runs/NATIVE-014"/manifest["parent"][:16]/"variance"
    rows = [suite.read_one(folder,sig,j) for j in jobs]
    assert suite.summarize(rows,sig)==io.read(folder/"comparison.json")
    result = {}
    for i,(family,n) in enumerate(suite.CELLS):
        a,r = [],[]
        for row in rows:
            if row["seed"][1]!=i:
                continue
            key, = [f for f in row["refs"] if "-k4-" in f]
            rec = io.read(old/(key+".json"))["body"]
            assert io.digest(io.canonical(rec))==row["refs"][key]
            pt = [p for p in rec["curve"] if p["paid"]["inverse"]<=262144][-1]
            assert pt["paid"]==row["archived"]["262144"]["4"]
            a.append(pt["updates"])
            r.append(row["curve"][str(pt["paid"]["inverse"])]["updates"])
        result[str(i)] = dict(family=family,n=n,A4_steps=a,new_steps=r,
            A4_per_site=mean(a)/(6*n-2),new_per_site=mean(r)/(8*n-2))
    payload = dict(source=sig,matched_to="A4",cap=262144,analysis="posthoc",cells=result)
    target = Path(__file__).with_name("updates.json")
    io.publish(target,payload)
    for v in result.values():
        print(f"{v['family']} n={v['n']}   A4 {v['A4_per_site']:.2f}   new {v['new_per_site']:.2f}")


if __name__=="__main__":
    main()
