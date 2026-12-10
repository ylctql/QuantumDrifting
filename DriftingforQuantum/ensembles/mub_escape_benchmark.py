"""Timing, resumable execution and censored paired analysis for the MUB experiment."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
import math
import time

from benchmark import Progress, measure_peak, save
import numpy as np
import torch
from filelock import FileLock
from threadpoolctl import threadpool_limits

from evaluation import write_csv
from graph_pairing import ANGLE_STEP, raw_field
from multiscale_benchmark import ROOT, SHARED, fingerprint
from mub_escape import (BIASES, CASES, COPIES, D, DIVISORS, Geometry, HORIZON, R,
                        Case, ShotRecords, component, initial, observe, pair)


SEEDS = tuple(range(9201,9217))
PILOT = (9051,)
FILES = (*SHARED, "guarded_ar.py", "graph_pairing.py", "trajectory_graph_data.py",
         "multiscale_benchmark.py", "mub_escape.py", "mub_escape_benchmark.py")
KEY = fingerprint(FILES)
EVENTS = ("exit","first","all")
LABELS = {"zero":"精确卡点","axis":"不稳定方向","mixed":"含横向扰动","bit":"单比特排列",
          "parity":"奇偶排列","shuffled":"随机排列","fixed":"固定重建","fresh":"每步重测"}


def preflight():
    g = Geometry()
    p = torch.full((D,),1/D,dtype=torch.float64)
    expected,_ = g.theory(p)
    delta = 1e-5
    x = g.curve(delta)
    f,_ = raw_field(x.requires_grad_(),g.target,p,g.actions,True,False)
    actual = 1+ANGLE_STEP*component(f,g.tangent(delta))/delta
    np.testing.assert_allclose(actual,expected,rtol=1e-7)
    for kind in ("parity","bit","shuffled"):
        x,p = initial(Case(kind,.02),9051,g)
        raw,_ = raw_field(x.detach().requires_grad_(),g.target,p,g.actions,False,False)
        _,speed = g.theory(p)
        np.testing.assert_allclose(float(raw.norm()/math.sqrt(D)),speed,rtol=1e-9)
    assert observe(g.eye,g)[:2] == (0.,0)
    assert observe(g.target,g)[1] == 32
    assert observe(g.curve(R*1.1),g)[0] > R
    # Generic complex input also checks the sign of the Y-setting reconstruction.
    phase = torch.exp(1j*torch.arange(D,dtype=torch.float64))
    src = g.target*phase
    est = ShotRecords(src,COPIES[-1],9051).draw()
    assert float((est*src.conj()).sum(1).abs().square().mean()) > .995
    return expected


def run_item(folder,case,seed,steps):
    torch.set_num_threads(1)
    with threadpool_limits(1):
        r = pair(case,seed,steps)
        r["peak_mib"] = measure_peak()
        save(folder/f"{case.name}-s{seed}.json",r)


def endpoint(values, horizon):
    observed = sorted(v for v in values if v is not None)
    rank = math.ceil(len(values)/2)
    median = observed[rank-1] if len(observed)>=rank else None
    capped = np.array([horizon if v is None else v for v in values],dtype=float)
    return len(observed),median,capped


def crossing(series):
    hits = np.flatnonzero(series>=R)
    return int(hits[0]) if hits.size else None


def analysis(folder,seeds,pilot):
    by_case = {}
    for c in CASES:
        by_case[c.name] = [json.loads((folder/f"{c.name}-s{s}.json").read_text(encoding="utf-8")) for s in seeds]
    n = len(seeds)
    boot = np.random.default_rng(4442).integers(n,size=(10000,n))
    seed_rows, pairs, summary, tests, budgets = [],[],[],[],[]
    lines = ["# 互无偏基的三种到达时间", "",
             "每步用干净目标评分。表格为达到次数/总数及生存中位步数；— 表示截至上限达到的不足一半。"
             "离开指相对原错误计算基的粒子均方根射影角首次达到 0.025 弧度，模式要求保真度至少 0.8，找全要求同一步同时覆盖 32 个。",""]
    if pilot:
        lines += ["本目录只用于校验和计时，采用独立种子及缩短的观察期。", ""]
    lines += ["|条件|取值|步数上限|方法|离开|首个|全部|", "|---|---:|---:|---|---|---|---|"]
    for case in CASES:
        rows = by_case[case.name]
        end = rows[0]["steps"]
        capped = {}
        for arm in ("ar","guard"):
            cells = []
            for event in EVENTS:
                count,median,times = endpoint([r["events"][arm][event] for r in rows],end)
                capped[arm,event] = times
                cells.append(f"{count}/{n}，{'—' if median is None else median}")
                summary.append(dict(case=case.name,arm=arm,event=event,horizon=end,hit=count,n=n,
                                    median=median,restricted_mean=times.mean()))
            lines.append(f"|{LABELS[case.kind]}|{case.value}|{end}|{arm}|"+"|".join(cells)+"|")
            for r in rows:
                seed_rows.append(dict(case=case.name,seed=r["seed"],arm=arm,horizon=end,**r["events"][arm],
                                      **r["initial_field"][arm],first_offpair=r["first_offpair"][arm],
                                      final_modes=r["last"][arm]["modes"],final_radius=r["last"][arm]["radius"],
                                      max_offpair=r["max_offpair"][arm],first_rescue=r["first_rescue"] if arm=="guard" else None))
                for e,k in r["events"][arm].items():
                    count = None
                    if k is not None:
                        count = D*int(case.value)*(k if case.kind=="fresh" else min(k,1)) if case.kind in ("fixed","fresh") else 0
                    seed_rows[-1][f"{e}_copies"] = count
        for event in EVENTS:
            delta = capped["guard",event]-capped["ar",event]
            lo,hi = np.quantile(delta[boot].mean(1),[.025,.975])
            pairs.append(dict(case=case.name,event=event,guard_minus_ar=delta.mean(),ci_low=lo,ci_high=hi))
    gain = by_case["zero-0"][0]["gain"]
    lam = (gain-1)/ANGLE_STEP
    half_cost = math.log(2)/math.log(gain)
    floor0 = by_case["zero-0"][0]["initial_field"]["guard"]["floor"]
    lines += ["", "## 初始偏差与不稳定方向", "",
              f"独立由零点几何系数得到 g={gain:.7f}。仅沿指定方向时，每次将初偏减半，"
              f"原版局部脱困预计多用约 {half_cost:.2f} 步。", "",
              "|初始角|原版线性预测|原版实测中位|修正步长下限预测|修正实测中位|", "|---:|---:|---:|---:|---:|"]
    for div in DIVISORS:
        group = by_case[Case("axis",div).name]
        actual = [endpoint([r["events"][arm]["exit"] for r in group],group[0]["steps"])[1] for arm in ("ar","guard")]
        pred = math.ceil(math.log(div)/math.log(gain))
        guard = math.ceil((R-R/div)/(ANGLE_STEP*floor0))
        lines.append(f"|{R/div:.7f}|{pred}|{show(actual[0])}|{guard}|{show(actual[1])}|")
        tests.append(dict(test="axis",value=div,predicted_ar=pred,observed_ar=actual[0],predicted_guard=guard,observed_guard=actual[1]))
    lines += ["", "轴向表的后两个模式时间取自未投影的完整更新。原理论曲线的最大模式保真度仅为 2/32。"
              "若轨迹后来有模式达标，请在 events.csv 对照其首次泄出互补双态子空间（RMS 振幅 > 1e-8）的时刻及备用方向触发时刻。"
              "mixed 初态含等总初始角的 10% 相对横向分量。", "", "## 相同权重、不同排列", "",
              "|重轻差参数 b|排列|理论首步速度|实测平均首步速度|原版在上限内离开|", "|---:|---|---:|---:|---:|"]
    for b in BIASES:
        for kind in ("parity","bit","shuffled"):
            group = by_case[Case(kind,b).name]
            speed = np.mean([r["initial_field"]["ar"]["raw_rms"] for r in group])
            expected = group[0]["predicted_weight_speed"]
            exits = sum(r["events"]["ar"]["exit"] is not None for r in group)
            lines.append(f"|{b}|{LABELS[kind]}|{expected:.6f}|{speed:.6f}|{exits}/{n}|")
            tests.append(dict(test="weight_speed",kind=kind,value=b,predicted_speed=expected,observed_speed=speed))
    lines += ["", "## 测量预算与式 (13)", "",
              "下表另用一维约束的原版场，先对同一步的角度在种子间取均方根，再求首次达阈步数。"
              "独立场探针估计噪声方差。固定重建按常量外力计算预测，每步重测按独立零均值外力计算。", "",
              "|每态拷贝|记录|独立探针标准差|预测 RMS 步|实测 RMS 步|首套重建平均保真度|",
              "|---:|---|---:|---:|---:|---:|"]
    noise_curves = []
    for m in COPIES:
        probes = np.array([z for r in by_case[Case("fresh",m).name] for z in r["probe_forces"]])
        sigma = float(probes.std(ddof=1))
        for kind in ("fresh","fixed"):
            group = by_case[Case(kind,m).name]
            z = np.array([r["scalar_angles"] for r in group])
            empirical = np.sqrt((z*z).mean(0))
            predicted = (math.log1p((gain**2-1)*R**2/(ANGLE_STEP*sigma)**2)/(2*math.log(gain)) if kind=="fresh"
                         else math.log1p(R*lam/np.sqrt(np.mean(probes**2)))/math.log(gain))
            t = crossing(empirical)
            fidelity = np.mean([r["first_target_fidelity"] for r in group])
            lines.append(f"|{m}|{LABELS[kind]}|{sigma:.6g}|{predicted:.1f}|{show(t)}|{fidelity:.5f}|")
            tests.append(dict(test="noise_rms",kind=kind,value=m,predicted=predicted,observed=t,sigma=sigma,
                              mean_force=probes.mean(),scaled_variance=m*sigma**2))
            noise_curves.extend(dict(copies=m,kind=kind,step=i,rms=v) for i,v in enumerate(empirical))
    lines += ["", f"弱噪声条件下，预算乘四的渐近 RMS 时间增量约 {half_cost:.2f} 步。绝对值拟合与这个增量均可由 theory.csv 检查。"
              "该定律不预测完整粒子首次通过时间或找全模式时间。强噪声、受限观察期或较少种子会限制解释。", "",
              "paired.csv 的差值使用截在各组上限的时间（修改版减原版），区间为逐项种子配对 bootstrap。"
              "相同的确定性运行不提供额外的独立证据。每次测量都覆盖全部 32 个类别，无标签抽批噪声。"]
    for low in COPIES:
        for high in (h for h in COPIES if h>low):
            k = high//low
            fresh = by_case[Case("fresh",low).name]
            fixed = by_case[Case("fixed",high).name]
            if k>min(fresh[0]["steps"],fixed[0]["steps"]):
                continue
            for arm in ("ar","guard"):
                for event in EVENTS:
                    def hits(items):
                        return np.array([int(r["events"][arm][event] is not None and r["events"][arm][event]<=k) for r in items])
                    a,b = hits(fresh),hits(fixed)
                    delta = a-b
                    lo,hi = np.quantile(delta[boot].mean(1),[.025,.975])
                    budgets.append(dict(fresh_per_state=low,fixed_per_state=high,step=k,total_copies=D*high,arm=arm,
                                        event=event,fresh_hits=int(a.sum()),fixed_hits=int(b.sum()),seeds=n,
                                        hit_rate_difference=delta.mean(),ci_low=lo,ci_high=hi))
    lines += ["", "matched_budget.csv 在第 4、16、64 步对齐两种记录方式的累计拷贝数和训练步数，再比较三个事件的达成率。"]
    flat = [r for rs in by_case.values() for r in rs]
    lines.append(f"共计 {sum(r['target_copies'] for r in flat):,} 份模拟训练拷贝；独立场探针另用 "
                 f"{sum(r['probe_copies'] for r in flat):,} 份。原版、修正及一维诊断共享记录。")
    for name,table in (("summary",summary),("events",seed_rows),("paired",pairs),("theory",tests),
                       ("noise_curves",noise_curves),("matched_budget",budgets)):
        write_csv(folder/f"{name}.csv",table)
    tmp = folder/"report.tmp"
    tmp.write_text("\n".join(lines)+"\n",encoding="utf8")
    tmp.replace(folder/"report.md")


def show(value):
    return "—" if value is None else str(value)


def pilot_steps(c):
    if c.kind=="zero" or (c.kind=="mixed" and c.value==16):
        return HORIZON
    if c.kind=="axis" and c.value in (16,128):
        return 110
    if c.kind in ("fixed","fresh") and c.value in (COPIES[0],COPIES[-1]):
        return 120
    if c.kind in ("parity","shuffled") and c.value==.02:
        return HORIZON
    return 8


def run(workers,pilot):
    seeds = PILOT if pilot else SEEDS
    folder = ROOT/"results"/f"mub-escape-{'pilot' if pilot else 'full'}-{KEY}"
    folder.mkdir(parents=True,exist_ok=True)
    print(f"Output: {folder}",flush=True)
    jobs = [(c,s) for s in seeds for c in CASES]
    with FileLock(str(folder/"active.lock"),timeout=0):
        todo = [(c,s) for c,s in jobs if not (folder/f"{c.name}-s{s}.json").is_file()]
        progress = Progress(len(jobs)-len(todo),len(jobs))
        progress.show("checking theory and measurement model")
        pool = None
        try:
            torch.set_num_threads(1)
            with threadpool_limits(1):
                gain = preflight()
            spans = {c.name:pilot_steps(c) if pilot else HORIZON for c in CASES}
            save(folder/"protocol.json",dict(seeds=seeds,steps=spans,eta=ANGLE_STEP,local_radius=R,fidelity=.8,
                 gain=gain,whole_batch=D,precision="complex128",workers=workers,balanced_rescue=True,
                 monitor="exact clean graph basis every step including zero; simultaneous coverage; administrative right censoring",
                 tomography="63 single-copy settings, normalized estimate of first density-matrix column; frozen or iid each step",
                 noise_instrument="unconstrained arms plus scalar projected original, 4 independent origin field probes per fresh seed/budget"))
            pool = ProcessPoolExecutor(max_workers=workers)
            queue,active = iter(todo),{}
            while True:
                while len(active)<workers:
                    job = next(queue,None)
                    if job is None:
                        break
                    c,s = job
                    active[pool.submit(run_item,folder,c,s,spans[c.name])] = f"{c.kind}/{s}"
                if not active:
                    break
                done,_ = wait(active,timeout=.5,return_when=FIRST_COMPLETED)
                for f in done:
                    f.result()
                    del active[f]
                    progress.done += 1
                progress.show("active " + ", ".join(active.values()))
            analysis(folder,seeds,pilot)
            if todo:
                save(folder/"timing.json",dict(session_seconds=time.perf_counter()-progress.start,workers=workers,
                     already_done=progress.start_done,finished_this_session=len(todo)))
            progress.show("complete",final=True)
            print(folder/"report.md",flush=True)
        except BaseException as exc:
            progress.show(f"stopped ({type(exc).__name__}); completed pairs saved",final=True)
            raise
        finally:
            if pool is not None:
                pool.shutdown(wait=True,cancel_futures=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,choices=range(1,5),default=3)
    parser.add_argument("--pilot",action="store_true")
    args = parser.parse_args()
    run(args.workers,args.pilot)
