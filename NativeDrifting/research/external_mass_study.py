"""One command for the external benchmark pilot, locked confirmation and Chinese report."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import os
from pathlib import Path
import sys
import time

for library in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[library] = "1"

import numpy as np
import scipy
from scipy.stats import chi2, nct, t
import run as io

ROOT = io.ROOT
sys.path.insert(0, str(ROOT/"experiments"))
from external_mass_cell import ARMS, STARTS, TASKS, VARIANTS, evaluate
from external_ensembles import BANK, xxz_bank

SPEC = "research/protocols/NATIVE-007.json"
INPUTS = (SPEC, "research/cards/NATIVE-007.md", "research/external_mass_study.py", "research/run.py",
          "research/prepare_external_xxz.py", "experiments/external_mass_cell.py",
          "experiments/external_ensembles.py", "experiments/branch_mass.py", BANK,
          "experiments/benchmark_collisions.py", "experiments/collision_sampling.py",
          "experiments/collision_training.py", "experiments/suite_sources.py",
          "research/notes/2026-12-08-quddpm/bench_data.py")
NAMES = {"mpe6":"六比特三簇", "ring2":"双比特相位环", "xxz4":"四自旋 XXZ"}
LABELS = {"move":"只移动","mass":"只调比例","joint":"联合"}
CASES = [v+"-"+i for v in VARIANTS for i in STARTS]
CONDITIONS = dict(zip(CASES, ("参考·结构初值","参考·随机初值","变化·结构初值","变化·随机初值")))


def audit(s, task, cases):
    if set(cases)!=set(CASES):
        raise ValueError("Missing paired condition")
    for case in cases.values():
        if set(case["arms"])!=set(ARMS):
            raise ValueError("Missing training arm")
        for a, arm in case["arms"].items():
            curve = arm["curve"]
            if [p["budget"] for p in curve] != s["tasks"][task]["budgets"]:
                raise ValueError("Wrong budget grid")
            if not .95 <= curve[-1]["bill"]["copies"]/curve[-1]["budget"] <= 1:
                raise ValueError("Final budget resolution failed")
            if arm["matched"]["step"]!=s["matched_steps"] or curve[-1]["step"]<s["matched_steps"]:
                raise ValueError("Missing equal-step control")
            for p in [*curve, arm["matched"]]:
                if not 0<=p["scores"]["ot"]<=1.00000001 or p["bill"]["copies"]>p.get("budget",curve[-1]["budget"]):
                    raise ValueError("Unfunded update or invalid OT")
            for bill in [p["bill"] for p in curve]+[arm["matched"]["bill"],arm["executed"]]:
                if (bill["copies"]!=sum(bill[z]["copies"] for z in ("P","Q")) or
                        bill["tangent_readouts"]!=sum(bill[z]["anchors"] for z in ("P","Q"))):
                    raise ValueError("Side accounting mismatch")
                for b in (bill["P"],bill["Q"]):
                    if not (b["copies"]==b["screen_inverses"]+b["anchors"] and
                            b["candidates"]==b["passes"]+b["rejected"] and
                            b["first_passes"]<=b["passes"] and b["first_trials"]<=b["candidates"] and
                            b["anchors"]==(0 if a=="mass" else b["passes"])):
                        raise ValueError("Screening accounting failed")
            if arm["executed"]["copies"] <= curve[-1]["budget"]:
                raise ValueError("Missing final crossing batch")


def read_receipt(path, key, sig, s):
    r = io.read(path)
    body = r["body"]
    if (r["sha256"]!=io.digest(io.canonical(body)) or body["key"]!=list(key) or
            body["signature"]!=sig or not 0<r["seconds"]<float("inf")):
        raise ValueError(f"Invalid receipt {path}")
    audit(s,key[1],body["cases"])
    return r


def worker(path,key,sig,s):
    tick = time.perf_counter()
    cases = evaluate(s,*key)
    audit(s,key[1],cases)
    body = {"signature":sig,"key":list(key),"cases":cases}
    r = {"body":body,"sha256":io.digest(io.canonical(body)),"seconds":time.perf_counter()-tick}
    try:
        io.publish(path,r)
    except ValueError:
        old = read_receipt(path,key,sig,s)
        if old["body"]!=body:
            raise
        return old
    return r


def collect(folder,stage,counts,sig,s,verify=False):
    dest = folder/stage
    if not verify:
        dest.mkdir(exist_ok=True)
    jobs = [(stage,k,i) for i in range(max(counts.values())) for k,n in counts.items() if i<n]
    records = {}
    todo = []
    for key in jobs:
        path = dest/f"{key[1]}-{key[2]:04}.json"
        if path.exists() or verify:
            records[key] = read_receipt(path,key,sig,s)
        else:
            todo.append((path,key))
    tick = last = time.monotonic()
    initial = len(records)
    def progress(state,force=False,final=False):
        nonlocal last
        now = time.monotonic()
        tty = sys.stderr.isatty()
        if not force and now-last < (.5 if tty else 30):
            return
        last = now
        n,total = len(records),len(jobs)
        elapsed = now-tick
        eta = f" ETA {elapsed*(total-n)/(n-initial):.0f}s" if initial<n<total else ""
        msg = f"{stage} {state}  {n}/{total}  {elapsed:.1f}s{eta}"
        print(("\r"+msg.ljust(85)) if tty else msg, file=sys.stderr,flush=True,
              end="" if tty and not final else "\n")
    progress("verified" if verify else ("cached" if not todo else "running"),True,not todo)
    if todo:
        queue = iter(todo)
        with ProcessPoolExecutor(s["workers"]) as pool:
            pending = {}
            def submit():
                job = next(queue,None)
                if job is not None:
                    path,key = job
                    pending[pool.submit(worker,path,key,sig,s)] = key
            try:
                for _ in range(min(len(todo),s["workers"])):
                    submit()
                while pending:
                    done,_ = wait(pending,timeout=.5,return_when=FIRST_COMPLETED)
                    for f in done:
                        key = pending.pop(f)
                        records[key] = f.result()
                        submit()
                    progress("running")
                progress("complete",True,True)
            except BaseException:
                for f in pending:
                    f.cancel()
                progress("stopped",True,True)
                raise
    return {task:[records[k] for k in jobs if k[1]==task] for task in counts}


def paired(rows,a,keys):
    def diff(case):
        arms = case["arms"]
        return arms[a]["curve"][-1]["scores"]["ot"]-arms["joint"]["curve"][-1]["scores"]["ot"]
    return np.array([np.mean([diff(r["body"]["cases"][k]) for k in keys]) for r in rows])


def design(s, records):
    n = np.arange(s["min_instances"],s["max_instances"]+1)
    cut = t.ppf(1-s["primary_alpha"]/12,n-1)
    plan = {"tasks":{}, "worker_seconds":0.0}
    for task,rows in records.items():
        df = len(rows)-1
        sd = max(float(paired(rows,a,CASES).std(ddof=1)) for a in ("move","mass"))
        upper = max(sd,1e-10)*np.sqrt(df/chi2.ppf(1-s["sd_upper_confidence"],df))
        half = cut*upper/np.sqrt(n)
        power = nct.sf(cut,n-1,s["power_gap"]*np.sqrt(n)/upper)
        ok = np.flatnonzero((half<=s["target_halfwidth"])&(power>=s["power_per_test"]))
        i = int(ok[0]) if len(ok) else -1
        seconds = float(np.mean([r["seconds"] for r in rows]))
        plan["tasks"][task] = {"n":int(n[i]),"pilot_sd":sd,"upper_sd":float(upper),
            "planned_halfwidth":float(half[i]),"planned_power":float(power[i]),"capped":len(ok)==0,
            "pilot_seconds":seconds,"receipts":[r["sha256"] for r in rows]}
        plan["worker_seconds"] += int(n[i])*seconds
    plan["wall_minutes"] = plan["worker_seconds"]/(60*s["workers"])
    return plan


def interval(values, alpha, margin):
    n = len(values)
    avg = float(values.mean())
    h = float(t.ppf(1-alpha/2,n-1)*values.std(ddof=1)/np.sqrt(n))
    lo,hi = avg-h,avg+h
    verdict = ("联合更好" if lo>margin else "联合更差" if hi < -margin else
               "实际等效" if lo > -margin and hi < margin else "未决")
    return {"delta":avg,"ci":[lo,hi],"halfwidth":h,"verdict":verdict,
            "joint_wins":int((values>1e-12).sum()),"n":n}


def summarize(records,s):
    report = {"tasks":{}}
    winners = ruled_out = 0
    safe, harm = True, False
    m = s["margin"]
    for task,rows in records.items():
        primary = {a:interval(paired(rows,a,CASES),s["primary_alpha"]/6,m) for a in ("move","mass")}
        subsets = {}
        for k in CASES:
            obs = [r["body"]["cases"][k] for r in rows]
            def mean(seq):
                return float(np.mean(list(seq)))
            arms = {}
            for a in ARMS:
                results = [o["arms"][a] for o in obs]
                final = [r["curve"][-1] for r in results]
                arms[a] = {"metrics":{key:mean(p["scores"][key] for p in final) for key in final[0]["scores"]},
                    "earlier_ot":mean(r["curve"][0]["scores"]["ot"] for r in results),
                    "matched_ot":mean(r["matched"]["scores"]["ot"] for r in results),
                    "matched_copies":mean(r["matched"]["bill"]["copies"] for r in results),
                    "steps":mean(p["step"] for p in final),"executed":mean(r["executed"]["copies"] for r in results),
                    "cost":{side:{key:mean(p["bill"][side][key] for p in final)
                                  for key in final[0]["bill"][side]} for side in ("P","Q")}}
            comparisons = {a:interval(paired(rows,a,[k]),s["subgroup_alpha"]/24,m) for a in ("move","mass")}
            subsets[k] = {"initial":mean(o["initial"]["ot"] for o in obs),
                          "real_real":mean(o["real_real_ot"] for o in obs),"arms":arms,"comparisons":comparisons}
            harm |= any(z["ci"][1] < -m for z in comparisons.values())
        joint_below_initial = np.mean([v["arms"]["joint"]["metrics"]["ot"]-v["initial"]
                                        for v in subsets.values()])<0
        winners += int(all(z["ci"][0]>m for z in primary.values()) and joint_below_initial)
        ruled_out += int(any(z["ci"][1]<m for z in primary.values()))
        safe &= all(z["ci"][0]>-m for z in primary.values())
        harm |= any(z["ci"][1]<-m for z in primary.values())
        report["tasks"][task] = {"n":len(rows),"primary":primary,"conditions":subsets}
    report["decision"] = ("支持在这组三类任务和预算上统一采用联合更新" if winners>=2 and safe and not harm else
                          "本预算下不支持统一替换，应按任务选择" if harm or ruled_out>=2 else
                          "统一替换的证据未决，应保留逐任务结果")
    return report


def markdown(report,s,plan,sig):
    count = sum(v["n"] for v in report["tasks"].values())
    lines = ["# 可学习生成比例 · 三项外部基准正式确认","",f"**{report['decision']}。**","",
        f"{count:,} 个独立确认实例，{count*12:,} 次有限副本模拟训练，开发实例另计。签名 `{sig[:16]}`。",
        "误差越小越好。每个实例含两个源条件、两类初值；主比较先在实例内等权平均。","",
        "| 任务 | 独立实例 | 对照 | 联合减少的 OT | 同时区间 | 联合胜出实例 | 判断 |",
        "|---|---:|---|---:|---|---:|---|"]
    for task,data in report["tasks"].items():
        for a,z in data["primary"].items():
            lo,hi = z["ci"]
            lines.append(f"| {NAMES[task]} | {data['n']} | {LABELS[a]} | {z['delta']:+.4f} | "
                         f"[{lo:+.4f}, {hi:+.4f}] | {z['joint_wins']}/{z['n']} | {z['verdict']} |")
    lines += ["","实用门槛 ±0.01。六个主比较及 24 个分条件比较分别分配 0.04 和 0.01 家族错误率。"
              "仅当区间完整通过对应门槛时作方向或实际等效判断。"]
    for task,data in report["tasks"].items():
        cfg = s["tasks"][task]
        p = plan["tasks"][task]
        lines += ["",f"## {NAMES[task]}","",f"最终上限每次 {cfg['budgets'][-1]:,} 份 P+Q 副本。"
                  f"开发估算区间半宽 {p['planned_halfwidth']:.4f}，样本量"
                  f"{'触及上限' if p['capped'] else '满足规划'}。","",
                  "| 条件 | 零步 | 只移动 | 只调比例 | 联合 | 真源对真源 |",
                  "|---|---:|---:|---:|---:|---:|"]
        for k,b in data["conditions"].items():
            vals = [b["arms"][a]["metrics"]["ot"] for a in ARMS]
            cells = [f"**{v:.4f}**" if v==min(vals) else f"{v:.4f}" for v in vals]
            lines.append(f"| {CONDITIONS[k]} | {b['initial']:.4f} | "+" | ".join(cells)+f" | {b['real_real']:.4f} |")
        metric_names = {"cluster_tv":"簇比例 TV","worst_center":"最差中心失真","spread_error":"簇宽误差",
                        "leakage":"泄漏","max_gap":"最大相位空缺","phase_error":"相位矩误差","zz_w1":"相邻 ZZ 分布 W1"}
        metrics = [x for x in next(iter(data["conditions"].values()))["arms"]["joint"]["metrics"] if x!="ot"]
        lines += ["","| 条件 | 方法 | 前档 OT | 同 12 步 OT | 同 12 步副本 | 末档步数 | 末档 P / Q | "+
                  " | ".join(metric_names[x] for x in metrics)+" |","|---|---|---:|---:|---:|---:|---|"+"---:|"*len(metrics)]
        for k,b in data["conditions"].items():
            for a,v in b["arms"].items():
                lines.append(f"| {CONDITIONS[k]} | {LABELS[a]} | {v['earlier_ot']:.4f} | {v['matched_ot']:.4f} | "
                    f"{v['matched_copies']:,.0f} | {v['steps']:.1f} | {v['cost']['P']['copies']:,.0f} / "
                    f"{v['cost']['Q']['copies']:,.0f} | "+" | ".join(f"{v['metrics'][x]:.4f}" for x in metrics)+" |")
    lines += ["","所有评分使用留出态矢。结论限于三种源、六个分支、两类初值及预设预算。"
              "逐条件校正区间、跨额执行账和筛选统计见同目录 comparison.json。",""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("pilot","confirm","verify"))
    action = parser.parse_args().action
    verify = action=="verify"
    s = io.read(ROOT/SPEC)
    xxz_bank()
    manifest = {"files":{f:io.digest((ROOT/f).read_bytes()) for f in INPUTS},"python":sys.version.split()[0],
                "numpy":np.__version__,"scipy":scipy.__version__}
    sig = io.digest(io.canonical(manifest))
    folder = ROOT/"runs"/s["card"]/sig[:16]
    def checked(name,data):
        if verify:
            if io.read(folder/name)!=data:
                raise ValueError(f"Mismatch: {name}")
        else:
            io.publish(folder/name,data)
    if not verify:
        folder.mkdir(parents=True,exist_ok=True)
    checked("manifest.json",manifest)
    pilots = collect(folder,"pilot",dict.fromkeys(TASKS,s["pilot_instances"]),sig,s,verify)
    plan = design(s,pilots)
    checked("plan.json",plan)
    counts = {k:v["n"] for k,v in plan["tasks"].items()}
    print(f"确认实例 {counts}，四进程预计 {plan['wall_minutes']:.1f} 分钟。",flush=True)
    if action=="pilot":
        print(folder/"plan.json")
        return
    if not verify:
        collect(folder,"confirm",counts,sig,s)
    records = collect(folder,"confirm",counts,sig,s,True)
    report = summarize(records,s)
    checked("comparison.json",report)
    output = folder/"结果.md"
    content = markdown(report,s,plan,sig)
    if verify or output.exists():
        if output.read_text(encoding="utf-8")!=content:
            raise ValueError("Human report differs from verified observations")
    else:
        import tempfile
        with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=folder,delete=False) as temp:
            temp.write(content)
        Path(temp.name).replace(output)
    print(report["decision"])
    print(output)


if __name__=="__main__":
    main()
