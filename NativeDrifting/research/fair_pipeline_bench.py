"""Time the real evaluation pipeline on timing seeds only; never tune or train benchmark teachers."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import fair_baselines as run
import fair_jobs as fj
from fair_jobs import io, old, cj
from curve_progress import Progress
from curve_score import backend
from fair_scores import Grader


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,nargs="+",default=[12,16])
    counts = parser.parse_args().workers
    spec = io.read(io.ROOT/fj.SPEC)
    info = fj.manifest(spec)
    sig = old.signature(info)
    test = dict(spec,test="bench",teachers=1,replicas=1,cache_limit=32768)
    # Common fixed schedule, no model choice. Use full endpoints and both K.
    lock = dict(choice={f"{m}-{c}-{k}":{"candidate":1} for m in spec["methods"]
                        for c in range(10) for k in spec["capacities"]})
    jobs = fj.jobs_for(test,"eval",lock)
    if any(j.saved or j.base!=spec["bench"] for j in jobs):
        raise ValueError("Test scope changed")
    out = dict(signature=sig,script_hash=io.digest(Path(__file__).read_bytes()),
               root=spec["bench"],paths=len(jobs),reads=len(jobs)*spec["caps"][-1],
               graders=6*len(jobs),runs=[])
    with Progress("CUDA",1) as bar:
        backend("cuda")
        bar.advance()
    for i,count in enumerate(counts,1):
        print(f"Pipeline {i}/{len(counts)} | {count} workers",flush=True)
        with TemporaryDirectory() as tmp,cj.pool(count) as pool:
            grader = Grader("cuda",spec["panel_id"])
            path = Path(tmp)
            norms = old.denominators(path,jobs,pool)
            with Progress("Warmup",1) as bar:
                # Populate JIT caches, including the CUDA FP64 kernel.
                import numpy as np
                j = next(j for j in jobs if j.cell==9)
                grader.score(j,np.zeros((j.k,34)),norms[j.base,j.cell,j.instance])
                bar.advance()
            start = time.monotonic()
            rows = run.stage(path,sig,test,jobs,pool,grader,norms,info["source"])
            elapsed = time.monotonic()-start
            if not all(r["teacher_point"] for r in rows.values()):
                raise ValueError("Missing passive snapshots")
            check = run.stage(path,sig,test,jobs,None,None,None,info["source"])
            # Physical fit parameters are tuples in memory and arrays in JSON.
            if io.canonical(rows)!=io.canonical(check):
                raise ValueError("Invalid receipts")
            out["runs"].append(dict(workers=count,wall=elapsed,sha256=old.signature(rows),
                                    peak_gpu_mib=grader.torch.cuda.max_memory_allocated()/2**20))
            print(out["runs"][-1],flush=True)
    if len({r["sha256"] for r in out["runs"]})!=1:
        raise ValueError("Worker count affected results")
    timing = fj.ROOT/"timing"
    timing.mkdir(exist_ok=True,parents=True)
    io.publish(timing/f"pipeline-{sig[:16]}-{time.time_ns()}.json",out)


if __name__=="__main__":
    main()
