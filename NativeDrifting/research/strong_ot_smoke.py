"""Isolated miniature pipeline. Placeholder arms only test layouts, never score methods."""
import os
from dataclasses import replace
from tempfile import TemporaryDirectory
from pathlib import Path
import strong_ot as run


def main():
    spec, _, _, info = run.settings()
    signature = run.old.signature(info)
    selected = run.io.read(run.ROOT/"timing/selected.json")
    assert signature == selected["signature"]
    test = dict(spec, test="check", tune_teachers=1, teachers=2, replicas=1, capacities=[4],
                primary=8192, decay_after=2048, teacher_cap=4096, caps=[8192,16384],
                match_caps=[8192,16384], test_panel=64, match=64)
    os.environ["NATIVE037_BLAS"] = str(selected["blas"])
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        grader = run.fs.Grader("cuda",test["panel_id"])
        with run.cj.pool(selected["workers"]) as pool:
            tune = run.fj.jobs_for(test,"tune")
            assert all(j.base==370535 for j in tune)
            norms = {(370535,c,k):1. for c in range(10) for k in range(2)}
            tuning = run.stage(path,signature,test,tune,pool,grader,norms)
            lock = run.select(test,tune,tuning)
            assert lock==run.select(test,tune,run.stage(path,signature,test,tune))
            jobs = run.fj.jobs_for(test,"eval",lock)
            assert all(j.base==370535 for j in jobs)
            esig = run.old.signature([signature,lock])
            rows = run.stage(path,esig,test,jobs,pool,grader,norms)
            assert rows==run.stage(path,esig,test,jobs)
        # Duplicate the tiny test arms to populate the six-column format only.
        mock = []
        for j in jobs:
            z = replace(j,rule=dict(cov="ot",sink="dot",sinkcov="qdm")[j.rule])
            rows[z.key] = rows[j.key]
            mock.append(z)
        jobs += mock
        aux = run.auxiliary(path,esig,test,jobs,rows,grader)
        assert aux==run.auxiliary(path,esig,test,jobs,rows,None)
        table, summary = run.summarize(test,jobs,rows,aux,lock)
        bills = [v for js,rs in ((tune,tuning),(jobs,rows)) for v in run.fb.accounting(js,rs,test)]
        for verify in [False,True]:
            run.fb.save_csv(path/"comparison.csv",table,verify)
            run.fb.save_csv(path/"resources.csv",bills,verify)
            run.fb.save_json(path/"summary.json",summary,verify)
        print("Isolated integration passed",len(tune),len(jobs)-len(mock),len(table),len(bills),signature)


if __name__=="__main__":
    main()
