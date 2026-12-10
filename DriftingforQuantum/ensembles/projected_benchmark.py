"""Run the paired, held-out projected-ensemble experiment; rerun to resume."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
import os
import time

for variable in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","RAYON_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["QISKIT_PARALLEL"] = "FALSE"

from benchmark import Progress, measure_peak, save
from evaluation import write_csv
from filelock import FileLock
from multiscale_benchmark import ROOT, SHARED, fingerprint
import numpy as np
from projected_circuit import ARMS, RATES, STEPS, nearest, signal, train
from projected_source import TEST, TRAIN, VALID, build_data, check_source
import torch
from threadpoolctl import threadpool_limits

DEV = tuple(range(23101,23104))
TEST_SEEDS = tuple(range(23201,23213))
SHOTS = (256,1024)
KEY = fingerprint((*SHARED,"guarded_ar.py","multiscale_benchmark.py","projected_source.py",
                   "projected_circuit.py","projected_benchmark.py"))


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def models(stage,settings,shots,pilot):
    if stage=="dev":
        return [(a,lr,(24,64) if pilot else STEPS) for a in ARMS for lr in RATES[a]]
    if pilot:
        return [(a,RATES[a][0],(64,)) for a in ARMS]
    return [(a,settings[str(shots)][a]["rate"],(settings[str(shots)][a]["steps"],)) for a in ARMS]


def path_for(folder,stage,seed,shots,arm,lr):
    return folder/f"fit-{stage}-{seed}-{shots}-{arm}-{lr}.json"


def group(folder,stage,seed,shots,settings,pilot):
    torch.set_num_threads(1)
    with threadpool_limits(1):
        start = time.perf_counter()
        stages = ("train","valid") if stage=="dev" else ("train","test")
        tag = f"{stage}-{seed}-{shots}"
        data = build_data(seed,shots,stages,folder/f"records-{tag}.npz")
        meta = folder/f"data-{tag}.json"
        if not meta.exists():
            info = dict(stage=stage,seed=seed,shots=shots,prepare_seconds=time.perf_counter()-start,
                        train_shots=12*2*len(TRAIN)*shots,
                        validation_shots=4*2*len(VALID)*shots if stage=="dev" else 0,
                        test_shots=8*2*len(TEST)*shots if stage=="test" else 0)
            if stage=="test":
                info.update(signal=signal(data["test"]),nearest=nearest(data))
            save(meta,info)
        for arm,lr,stops in models(stage,settings,shots,pilot):
            out = path_for(folder,stage,seed,shots,arm,lr)
            if out.exists():
                continue
            start = time.perf_counter()
            result = train(data,arm,lr,seed,stops,stage=="dev",folder/"stop.request")
            result.update(seed=seed,shots=shots,stage=stage,arm=arm,rate=lr,stops=stops,
                          wall=time.perf_counter()-start,peak_mib=measure_peak())
            save(out,result)


def schedule(pool,folder,jobs,settings,pilot,progress):
    todo = {}
    for stage,seed,shots in jobs:
        entries = models(stage,settings,shots,pilot)
        if any(not path_for(folder,stage,seed,shots,a,lr).exists() for a,lr,_ in entries):
            todo[pool.submit(group,folder,stage,seed,shots,settings,pilot)] = stage
    while todo:
        completed,_ = wait(todo,timeout=.5,return_when=FIRST_COMPLETED)
        label = next(iter(todo.values()))
        for f in completed:
            f.result()
            del todo[f]
        progress.done = len(list(folder.glob("fit-*.json")))
        progress.show("validation grid" if label=="dev" else "held-out circuit evaluation")


def select(folder,shots_set):
    runs = [read(p) for p in folder.glob("fit-dev-*.json")]
    selected = {}
    for s in shots_set:
        selected[str(s)] = {}
        for a in ARMS:
            group_runs = [r for r in runs if r["shots"]==s and r["arm"]==a]
            options = []
            for lr in RATES[a]:
                sub = [r for r in group_runs if r["rate"]==lr]
                for k in sub[0]["validation"]:
                    options.append((float(np.mean([r["validation"][k] for r in sub])),int(k),lr))
            val,steps,rate = min(options)
            selected[str(s)][a] = dict(rate=rate,steps=steps,validation=val)
    return selected


def summarize(folder,pilot):
    runs = [read(p) for p in sorted(folder.glob("fit-test-*.json"))]
    meta = [read(p) for p in sorted(folder.glob("data-*.json"))]
    results,instances,summary,diffs = [],[],[],[]
    tests = {(r["shots"],r["seed"]):r for r in meta if r["stage"]=="test"}
    for (s,seed),r in tests.items():
        runs.append(dict(arm="nearest",scores=r["nearest"],seed=seed,shots=s))
    for r in runs:
        arm,s,seed = r["arm"],r["shots"],r["seed"]
        ref = tests[s,seed]["signal"]
        scores = r["scores"]
        mse = np.mean([v["mse"] for v in scores])
        row = dict(arm=arm,shots=s,seed=seed,rmse=np.sqrt(mse),
                   normalized_rmse=np.sqrt(mse)/ref["gap_rms"],
                   shot_rmse=np.sqrt(np.mean([v["shot_mse"] for v in scores])),
                   basis_accuracy=np.mean([v["mse"]<v["wrong_mse"] for v in scores]),
                   entropy_w1=np.mean([v["entropy_w1"] for v in scores]),
                   mean_rho_fro=np.mean([v["mean_rho_fro"] for v in scores]))
        if arm!="nearest":
            row.update(train_seconds=r["train_seconds"],steps=r["stops"][-1],params=r["params"],
                       cpu_ms=r["cpu_ms_per_sample"],**r["hardware"],**r["actions"])
        results.append(row)
        instances.extend(dict(arm=arm,shots=s,seed=seed,**v) for v in scores)
    lines = ["# 投影系综生成实验","",
             "每个种子使用全新线路参数、测量记录和初始化。主指标为未见线路及未用于训练或选参的九个 Pauli 二阶矩 RMSE。"
             "分数比该种子的两目标差异得到归一误差。纠缠是第一比特对其余系统的纠缠熵分布距离。",""]
    if pilot:
        lines += ["此目录仅用于信号和成本校验；训练较短，两个预算各一个独立测试种子，不作方法排名。",""]
    lines += ["|每设置制备数|方法|留出 RMSE|含测量噪声 RMSE|正确基比例|纠缠距离(bit)|训练秒|单样本 CPU 毫秒|CX 数|深度|",
              "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s in sorted({r["shots"] for r in results}):
        for a in (*ARMS,"nearest"):
            rows = [r for r in results if r["arm"]==a and r["shots"]==s]
            item = {k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ("arm","shots","seed")}
            summary.append(dict(arm=a,shots=s,seeds=len(rows),**item))
            keys = ("rmse","shot_rmse","basis_accuracy","entropy_w1","train_seconds","cpu_ms","cx","depth")
            lines.append("|"+str(s)+"|"+a+"|"+"|".join(f"{item[k]:.4f}" if k in item else "—" for k in keys)+"|")
        pairs = (("ar","moment"),("ar","nearest"),("ar","label_fit"),("guard","ar"),("guard","first_noise"),("ar","diffusion"))
        for a,b in pairs:
            left = sorted((r for r in results if r["arm"]==a and r["shots"]==s),key=lambda r:r["seed"])
            right = sorted((r for r in results if r["arm"]==b and r["shots"]==s),key=lambda r:r["seed"])
            for metric in ("rmse","normalized_rmse","shot_rmse","entropy_w1"):
                delta = np.array([x[metric]-y[metric] for x,y in zip(left,right,strict=True)])
                bs = np.random.default_rng(889).choice(delta,size=(10000,len(delta))).mean(1)
                entry = dict(shots=s,comparison=f"{a} minus {b}",metric=metric,delta=float(delta.mean()))
                if len(delta)>1:
                    entry.update(zip(("lo95","hi95"),map(float,np.quantile(bs,[.025,.975]))))
                diffs.append(entry)
    signals = [dict(shots=s,seed=seed,**r["signal"]) for (s,seed),r in tests.items()]
    lines += ["","有限记录在独立测试线路上的信号（目标间距 / 测量误差）："]
    for s in sorted({r["shots"] for r in signals}):
        vals = [r for r in signals if r["shots"]==s]
        lines.append(f"- 每设置 {s} 次：{np.mean([v['gap_rms'] for v in vals]):.4f} / "
                     f"{np.mean([v['record_noise'] for v in vals]):.4f}。")
    lines += ["","预先指定 1024 次为主分析，256 次作低预算复核。paired.csv 按独立种子配对；各比较的区间为逐项区间。"
              "先看原版对直接矩匹配、按已测得的 B 标签监督拟合及近邻检索，再看完整修正对原版及一次扰动。比较扩散推理资源时，"
              "要求 ar−diffusion 的归一误差配对区间上限小于 0.10，容差以两目标间距计。","",
              "五个一步方法共用浅层线路、三位均匀潜变量和完整枚举。扩散用条件化射影扩散网络，32 个逆步、每个评估条件抽 256 个生成态。"
              "推理 CPU 时间是生成一个模拟态的时间；另在同一线性连接、U/CX 门集编译实际输出。扩散先在经典端采样，再做通用态制备。"
              "编译时间与门数见 per_seed.csv；各方法取四个制备实例的中位数。近邻直接复用最近训练线路的测量重建态。","",
              f"各方法共享原始记录。训练 {sum(r['train_shots'] for r in meta):,} 次、验证 "
              f"{sum(r['validation_shots'] for r in meta):,} 次、独立测试 {sum(r['test_shots'] for r in meta):,} 次六比特源制备。"]
    if not pilot:
        lines += ["","## 主预算的配对比较","",
                  "|方法差值（前者减后者）|归一误差差|种子配对 95% 区间|",
                  "|---|---:|---:|"]
        for d in diffs:
            if d["shots"]==1024 and d["metric"]=="normalized_rmse":
                lines.append(f"|{d['comparison']}|{d['delta']:+.4f}|[{d['lo95']:+.4f}, {d['hi95']:+.4f}]|")
        chosen = read(folder/"chosen.json")
        boundary = [f"{s}/{a}" for s,methods in chosen.items() for a,v in methods.items()
                    if v["steps"]==max(STEPS)]
        if boundary:
            lines.append("\n以下设置在最长训练步数上取得最低验证误差，延长训练的效果待验证。"
                         + "、".join(boundary)+"。")
    for name,rows in (("per_seed",results),("per_instance",instances),("summary",summary),
                      ("paired",diffs),("signal",signals)):
        write_csv(folder/f"{name}.csv",rows)
    tmp = folder/"report.tmp"
    tmp.write_text("\n".join(lines)+"\n",encoding="utf8")
    tmp.replace(folder/"report.md")


def run(workers,pilot):
    start = time.perf_counter()
    folder = ROOT/"results"/f"projected-{'pilot' if pilot else 'full'}-{KEY}"
    folder.mkdir(parents=True,exist_ok=True)
    dev = [("dev",23001,256)] if pilot else [("dev",j,s) for j in DEV for s in SHOTS]
    test = [("test",23002,256),("test",23003,1024)] if pilot else [("test",j,s) for j in TEST_SEEDS for s in SHOTS]
    total = len(dev)*sum(len(RATES[a]) for a in ARMS)+len(test)*len(ARMS)
    with FileLock(str(folder/"active.lock"),timeout=0):
        progress = Progress(len(list(folder.glob("fit-*.json"))),total)
        print(folder,flush=True)
        progress.show("checking Bell control and measurement convention")
        pool = None
        try:
            (folder/"stop.request").unlink(missing_ok=True)
            check_source()
            save(folder/"protocol.json",dict(training_settings=TRAIN,validation_settings=VALID,
                 held_settings=TEST,development=dev,test=test,arms=ARMS,rates=RATES,
                 train_checkpoints=(24,64) if pilot else STEPS,selection="mean validation circuit RMSE",
                 circuits_per_split=[12,4,8],worker_count=workers,source_qubits=6,generator_qubits=3,
                 primary_budget=1024,quality_margin_in_signal_units=.10))
            pool = ProcessPoolExecutor(max_workers=workers)
            if pilot:
                schedule(pool,folder,dev+test,{},True,progress)
            else:
                schedule(pool,folder,dev,{},False,progress)
                chosen = select(folder,SHOTS)
                save(folder/"chosen.json",chosen)
                schedule(pool,folder,test,chosen,False,progress)
            summarize(folder,pilot)
            if progress.start_done < total:
                save(folder/"timing.json",dict(session_seconds=time.perf_counter()-start,workers=workers,
                     already_done=progress.start_done,finished=progress.done-progress.start_done))
            progress.show("complete",final=True)
            print(folder/"report.md",flush=True)
        except BaseException as e:
            (folder/"stop.request").touch()
            progress.done = len(list(folder.glob("fit-*.json")))
            progress.show(f"stopped ({type(e).__name__}); completed fits saved",final=True)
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
