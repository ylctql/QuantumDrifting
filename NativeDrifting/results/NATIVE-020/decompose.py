"""Post-hoc diagnostic on unchanged NATIVE-020 scoring panels. No training."""
import csv
from io import StringIO
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT/"research"))
import budget_curves as bc
from curve_score import CELLS, WEIGHTS, Panels
from curve_report import atomic
from curve_progress import Progress
import numpy as np

io = bc.io
folder = ROOT/"runs/NATIVE-020/e18d24155899cd92"


def components(scorer, j, state, norm):
    ids = (j.base, j.cell, j.instance)
    w = scorer.upload(np.asarray(state["weights"]))
    results = []
    for i in range(2):
        a, within_p, cols = scorer.target(*ids, i, j.panel)
        z = scorer.design(*ids, j.replica, j.k, i, j.panel)
        b = scorer.student(z, w, CELLS[j.cell][1])
        cross = scorer.distance(a, b, cols).mean()
        within_q = scorer.within(b)
        results.append(scorer.torch.stack((cross, within_p, within_q))/norm)
    raw = scorer.torch.stack(results).cpu().numpy()
    err = raw @ np.array([2., -1., -1.])
    np.testing.assert_allclose(err, state["scores"], rtol=0, atol=1e-8)
    a, p, q = raw.mean(axis=0)
    return dict(S=err.mean(), cross=a, teacher=p, student=q, ratio=q/p,
                max_abs_error=np.max(np.abs(err-state["scores"])))


def main():
    spec = io.read(ROOT/bc.cj.SPEC)
    sig = bc.signature(bc.manifest(spec, "cuda"))
    summary = io.read(folder/"summary.json")
    assert sig == summary["signature"] == bc.signature(io.read(folder/"manifest.json"))
    jobs = bc.cj.build(spec)
    ds = bc.denominators(folder, jobs, None)
    scorer = Panels("cuda", spec["panel_id"])
    rows = []
    for cap in (262144, 2097152, 131072, 1048576):
        record = next(p for p in summary["points"] if p["cap"]==cap)
        with Progress(f"Re-score {cap}",len(jobs)) as bar:
            for j in jobs:
                rec = io.read(folder/str(cap)/(j.key+".json"))
                state = rec["row"]
                assert rec["sha256"] == bc.signature([sig,j.key,cap,state])
                bc.audit(j,cap,state,None)
                v = components(scorer,j,state,ds[j.base,j.cell,j.instance])
                rows.append(dict(cap=cap,task="%s-%dq"%CELLS[j.cell],cell=j.cell,teacher_id=j.instance,
                                 replica=j.replica,k=j.k,rule=j.rule,candidate=j.candidate,
                                 updates=state["updates"],**v))
                bar.advance()
            for method in ("ot","qdm"):
                group = [r for r in rows if r["cap"]==cap and r["rule"]==method]
                m = {v:sum(WEIGHTS[r["cell"]]*r[v] for r in group)/32 for v in ("S","cross","teacher","student","ratio")}
                assert len(group)==320 and abs(m["S"]-record["suite"][method])<1e-8
                print(cap,method,{k:round(v,6) for k,v in m.items()},flush=True)
        text = StringIO()
        writer = csv.DictWriter(text, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        atomic(OUT/"components.csv",text.getvalue().encode("utf8"))


if __name__=="__main__":
    main()
