"""Complete the 4/6-qubit by 512/2048-copies factorial on the same GHZ-Y seeds."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path

from filelock import FileLock
from benchmark import Progress, save
from scale_study import run_jobs, summarize


def main():
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256(b"".join((root/f).read_bytes() for f in
        ("scale_study.py","models.py","data.py","evaluation.py","benchmark.py"))).hexdigest()[:10]
    out = root/"results"/f"scale-copies-{digest}"
    out.mkdir(parents=True,exist_ok=True)
    jobs = [(out,"test","phase_y",n,copies,s,[("default","default"),("ar","default")],(400,))
            for n,copies in ((4,2048),(6,512)) for s in range(2701,2706)]
    with FileLock(str(out/"active.lock"),timeout=0):
        save(out/"protocol.json",dict(paired_pilot=f"scale-pilot-{digest}",task="phase_y",
                                      cells=[[4,2048],[6,512]],seeds=list(range(2701,2706)),
                                      lr=.001,steps=400,batch=32,train_states=96))
        progress = Progress(len(list(out.glob("test-*.json"))),len(jobs))
        progress.show("starting measurement budget controls")
        try:
            with ProcessPoolExecutor(max_workers=2) as pool:
                run_jobs(pool,jobs,progress,"matching copies")
            summarize(out)
            progress.show("complete",final=True)
        except BaseException as exc:
            progress.show(f"stopped ({type(exc).__name__}); completed groups saved",final=True)
            raise


if __name__=="__main__":
    main()
