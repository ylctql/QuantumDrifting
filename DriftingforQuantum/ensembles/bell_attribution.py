"""Prepare or run the BELL-003 fixed-receipt uncertainty experiment on CPU."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from bell_attribution_core import (CANDIDATES, D, INITS, LEVELS, MASKS, METHODS, OUTER, PAIRS,
                                   check_replay, context, np, run_pilot, torch)
from bell_attribution_report import write_report
from bell_one_step import ROOT, SEEDS, Progress, read, result_folder, save
from bell_one_step_probe import PILOTS, folder_path
from benchmark import measure_peak
from filelock import FileLock, Timeout
import scipy

PROJECT = ROOT.parent
CARD = "research/cards/BELL-003.md"
ARCHIVE = ROOT/"results"/"bell-one-step-dev-b19934e43437"/"probe-2b74accd3a5c"
N_PILOTS = len(SEEDS)*len(INITS)*PILOTS


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def inputs():
    if folder_path()!=ARCHIVE or result_folder()!=ARCHIVE.parent:
        raise ValueError("Historical code/protocol signature differs from the sealed BELL-002 archive")
    files = [Path(__file__).resolve(),ROOT/"bell_attribution_core.py",ROOT/"bell_attribution_report.py",PROJECT/CARD]
    cells, scores = {}, {}
    for seed in SEEDS:
        for init in INITS:
            pf = ARCHIVE/f"{seed}-{init}.json"
            sf = ARCHIVE.parent/f"{seed}-{init}-0.json"
            files.extend([pf,sf])
            paid,score = read(pf),read(sf)
            if (seed,init)!=(paid["seed"],paid["init"]) or any(paid[k]!=score[k] for k in ("seed","init","control","gates")):
                raise ValueError(f"Paired inputs disagree: {pf}")
            if sorted(r["rep"] for r in paid["pilots"])!=list(range(PILOTS)):
                raise ValueError(f"Missing or duplicate paid receipt: {pf}")
            for r in paid["pilots"]:
                if not 0<=r["equal"]<=PAIRS or set(r["decisions"])!=set(METHODS):
                    raise ValueError(f"Incomplete paid input: {pf}")
                for side in ("pos","neg"):
                    a = np.asarray(r[side])
                    if a.shape!=(D,4) or a.min()<0 or not np.all(a.sum(1)==CANDIDATES):
                        raise ValueError(f"Invalid candidate counts: {pf}")
                cells[seed,init,r["rep"]] = r
            scores[seed,init] = score
    spec = dict(files={p.relative_to(PROJECT).as_posix():digest(p) for p in files},
                input_signature=ARCHIVE.relative_to(PROJECT).as_posix(),
                python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,
                scipy=scipy.__version__,backend="CPU, 1 intra-op thread",pilots=len(cells),
                inner=LEVELS,outer=OUTER,substitutions=MASKS)
    signature = hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:12]
    folder = ROOT/"results"/f"bell-attribution-dev-{signature}"
    return folder,spec,cells,scores


def checkpoint(folder,status):
    """Register actual full runs only, without changing any other active research card."""
    rel = folder.relative_to(PROJECT).as_posix()
    evidence = [CARD,"ensembles/bell_attribution.py",rel+"/manifest.json"]
    running = status=="running"
    if not running:
        evidence.append(rel+"/report.md")
    latest = read(sorted((PROJECT/"research"/"ledger").glob("*.json"))[-1])
    if latest["card"]!=CARD or latest["status"] not in ("ready","running","blocked"):
        return
    if latest["status"]==status and latest["evidence"]==evidence:
        return
    cmd = [sys.executable,"-B","-X","utf8",str(PROJECT/"research"/"loop.py")]
    with tempfile.TemporaryDirectory() as area:
        file = Path(area)/"entry.json"
        subprocess.run([*cmd,"draft","checkpoint",str(file)],cwd=PROJECT,check=True,capture_output=True)
        entry = read(file)
        if entry["base"]!=latest["revision"]:
            return
        entry.update(status=status,evidence=evidence,
                     summary="BELL-003 正式运行，按已核验的部署收据续跑。" if running else
                             "384 份重放和方差归因均已完成，逐源图、输入替换表和结果报告已经落盘。",
                     why="区分内层模拟、输入不确定性和中心偏差，沿用八个开发源。",
                     next=("从根运行 python -B -X utf8 -u ensembles/bell_attribution.py run，签名目录 "+rel
                           if running else "读取 "+rel+"/report.md，按卡复核逐源敏感性和付费选档收益后结案。"))
        file.write_text(json.dumps(entry,ensure_ascii=False),encoding="utf-8")
        subprocess.run([*cmd,"save",str(file)],cwd=PROJECT,check=True,capture_output=True)


def receipt(path, key, folder, stage, results=None):
    seed,init,rep = key
    identity = dict(seed=seed, init=init, rep=rep, signature=folder.name, stage=stage)
    if results is not None:
        data = dict(identity,results=results)
        data["checksum"] = hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
        save(path,data)
        return data
    if not path.exists():
        return None
    data = read(path)
    check = data.pop("checksum")
    if any(data[k]!=v for k,v in identity.items()) or check!=hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest():
        raise ValueError(f"Damaged or mismatched receipt: {path}")
    return data


def ready_context(key, scores, cache):
    si = key[:2]
    if si not in cache:
        cache[si] = context(*si,scores[si])
    return cache[si]


def stage_run(folder, stage, cells, scores):
    sub = folder/stage
    sub.mkdir(exist_ok=True)
    files = {k:sub/f"{k[0]}-{k[1]}-{k[2]:02}.json" for k in cells}
    complete = {k:r for k,path in files.items() if (r:=receipt(path,k,folder,stage)) is not None}
    progress = Progress(len(complete),len(files))
    cache = {}
    try:
        progress.show(stage)
        for key,p in cells.items():
            if key in complete:
                continue
            s,i,rep = key
            label = f"{stage} {s} {i} {rep+1}/{PILOTS}"
            ctx = ready_context(key,scores,cache)
            progress.show(label)
            if stage=="replay":
                check_replay(p,ctx[0],s,i)
                value = {"methods_verified":len(METHODS)}
            else:
                value = run_pilot(p,ctx,s,i,lambda f:progress.show(label,f))
            complete[key] = receipt(files[key],key,folder,stage,value)
            progress.done += 1
    except BaseException as exc:
        progress.show(f"{stage} stopped {type(exc).__name__}",final=True)
        raise
    progress.show(stage+" complete",final=True)
    return list(complete.values())


def prepare(folder,cells,scores):
    # Cover every source and initialization in the old-decision regression; time two full-size cases.
    cache, times, sample = {}, [], []
    progress = Progress(0,len(scores))
    replay_seconds = []
    try:
        for s,i in scores:
            key = s,i,0
            ctx = ready_context(key,scores,cache)
            progress.show(f"check original {s} {i}")
            start = time.perf_counter()
            check_replay(cells[key],ctx[0],s,i)
            replay_seconds.append(time.perf_counter()-start)
            progress.done += 1
        progress.show("sampled replay verified",final=True)
        progress = Progress(0,2)
        for s,i in ((SEEDS[0],"random"),(SEEDS[-1],"structured")):
            key = s,i,0
            label = f"timing {s} {i}"
            progress.show(label)
            start = time.perf_counter()
            r = run_pilot(cells[key],cache[s,i],s,i,lambda f:progress.show(label,f))
            times.append(time.perf_counter()-start)
            sample.append(dict(seed=s,init=i,rep=0,results=r))
            progress.done += 1
        progress.show("timing complete",final=True)
        # Use the actual save, restore, integrity-check and report paths in scratch space.
        with tempfile.TemporaryDirectory() as area:
            scratch = Path(area)
            for r in sample:
                k = r["seed"],r["init"],r["rep"]
                p = scratch/f"{k[0]}.json"
                receipt(p,k,folder,"attribution",r["results"])
                assert receipt(p,k,folder,"attribution")["results"]==r["results"]
            write_report(scratch,sample,scores)
            for name in ("input-substitutions.csv","cases.csv","variance-by-source.png","report.md"):
                assert (scratch/name).stat().st_size>0
            size_per_pilot = max((scratch/f"{r['seed']}.json").stat().st_size for r in sample)
    except BaseException as exc:
        progress.show(f"prepare stopped {type(exc).__name__}",final=True)
        raise
    data = dict(signature=folder.name,inputs_validated=len(cells),replays_checked=len(scores),
                benchmark_cases=[[r["seed"],r["init"],r["rep"]] for r in sample],
                seconds_per_full_pilot=times,replay_seconds_per_pilot=replay_seconds,
                estimated_seconds=N_PILOTS*(np.mean(times)+np.median(replay_seconds)),
                timing_range_seconds=[N_PILOTS*(t+np.median(replay_seconds)) for t in (min(times),max(times))],
                measured_peak_mib=measure_peak(),attribution_bytes_per_pilot=size_per_pilot,
                classical_adam_updates=N_PILOTS*4*OUTER*(32+5*LEVELS[-1]),
                new_physical_calls=dict(target=0,model=0,inverse=0))
    save(folder/"preparation.json",data)
    print(json.dumps(data,indent=2),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("prepare","run"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    folder,spec,cells,scores = inputs()
    folder.mkdir(parents=True,exist_ok=True)
    print(f"BELL-003 {args.mode} | {folder}",flush=True)
    with FileLock(folder/"run.lock",timeout=0):
        save(folder/"manifest.json",spec)
        if args.mode=="prepare":
            prepare(folder,cells,scores)
            return
        checkpoint(folder,"running")
        stage_run(folder,"replay",cells,scores)
        rec = stage_run(folder,"attribution",cells,scores)
        progress = Progress(0,1)
        try:
            progress.show("scoring and figures")
            write_report(folder,rec,scores)
            checkpoint(folder,"ready")
        except BaseException as exc:
            progress.show(f"report stopped {type(exc).__name__}",final=True)
            raise
        progress.done = 1
        progress.show("report complete",final=True)
        print(folder/"report.md",flush=True)


if __name__=="__main__":
    try:
        main()
    except Timeout as exc:
        sys.exit(f"Another process owns this run: {exc.lock_file}")
    except KeyboardInterrupt:
        sys.exit(130)
