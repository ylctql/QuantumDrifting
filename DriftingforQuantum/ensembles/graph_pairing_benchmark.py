"""Noiseless paired attribution study for graph-state rescue."""
import argparse
import json
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

from benchmark import Progress, measure_peak, save
import numpy as np
import torch
from filelock import FileLock
from threadpoolctl import threadpool_limits

from evaluation import write_csv
from graph_pairing import ANGLE_STEP, ARMS, CASES, STEPS, fit, inputs, tv_floor, weighted_geometry
from guarded_ar import EPSILON, TEMPERATURES, discrepancy
from multiscale_benchmark import ROOT, SHARED, fingerprint
from scale_study import attraction, pauli_actions


SEEDS = tuple(range(8101,8125))
CAL_SEED = 7101
FILES = (*SHARED, "multiscale_benchmark.py", "guarded_ar.py", "trajectory_graph_data.py",
         "trajectory_graph_benchmark.py", "graph_pairing.py", "graph_pairing_benchmark.py")
KEY = fingerprint(FILES)
CASE_NAMES = {"base":"32 粒子，均匀", "small":"16 粒子，均匀", "large":"64 粒子，均匀",
              "skew50":"32 粒子，8 个模式占 50%", "skew75":"32 粒子，8 个模式占 75%"}
NAMES = {"ar":"原版", "guard_balanced":"完整修正＋均衡配对", "guard_iid":"完整修正＋有放回",
         "first_balanced":"首步均衡配对", "first_iid":"首步有放回", "first_noise":"首步随机扰动",
         "guard_noise":"完整修正＋随机方向"}
COMPARISONS = (("guard_balanced","guard_iid"),("guard_iid","ar"),("guard_balanced","ar"),
               ("first_balanced","first_iid"),("guard_balanced","first_balanced"),("guard_iid","first_iid"),
               ("first_iid","first_noise"),("guard_iid","guard_noise"),("first_noise","ar"))


def check_geometry():
    # Compare the exact weighted formula to integer repetitions at equal class mass.
    x, target, _ = inputs("large", CAL_SEED)
    gen = torch.Generator().manual_seed(441)
    perturb = torch.randn(x.shape, dtype=x.dtype, generator=gen)
    x = torch.nn.functional.normalize(x+.03*perturb,dim=1).requires_grad_()
    counts = torch.tensor([3]*16+[1]*16)
    repeated = torch.repeat_interleave(target, counts, dim=0)
    actions = pauli_actions(5)
    loss, d = weighted_geometry(x,target,counts.double()/64,actions)
    ref = attraction(x,repeated,actions,TEMPERATURES)
    torch.testing.assert_close(loss,ref,atol=1e-10,rtol=1e-10)
    torch.testing.assert_close(torch.autograd.grad(loss,x)[0],torch.autograd.grad(ref,x)[0],atol=1e-10,rtol=1e-10)
    np.testing.assert_allclose(d,discrepancy(x.detach(),repeated,actions,True)[1],atol=1e-10)


def check_replication(arms):
    archive = ROOT / "results" / ("trajectory-graph-full-" + fingerprint(FILES[:-2]))
    old = json.loads((archive/f"graph_exact-{CAL_SEED}.json").read_text(encoding="utf8"))
    for arm, ref in (("ar","ar"),("guard_balanced","guard")):
        now = arms[arm]
        before = old["arms"][ref]
        for point in now["curve"]:
            prior = next(p for p in before["curve"] if p["step"] == point["step"])
            assert point["modes"] == prior["modes_found"]
            np.testing.assert_allclose([point["tv"],point["best_fidelity"]],
                                       [prior["mode_tv"],prior["mean_best_fidelity"]],atol=1e-10,rtol=0)
        if arm == "guard_balanced":
            assert now["counts"] == before["counts"]


def run_group(folder, case, seed, steps, calibration):
    torch.set_num_threads(1)
    with threadpool_limits(1):
        started = time.perf_counter()
        if calibration:
            fit(case,"guard_iid",seed+33000,2)
        warm = time.perf_counter()-started
        order = list(np.random.default_rng(seed+85000).permutation(ARMS))
        arms = {str(arm):fit(case,str(arm),seed,steps) for arm in order}
        if calibration and case == "base":
            check_geometry()
            check_replication(arms)
        for arm in ARMS:
            first = arms[arm]["first"]
            if first["action"] in ("forced","rescue"):
                np.testing.assert_allclose(first["applied_rms"], first["floor"], atol=2e-12)
        if case == "base":
            for policy in ("balanced","iid"):
                assert arms["guard_"+policy]["first"]["ids"] == arms["first_"+policy]["first"]["ids"]
        _, _, p = inputs(case,seed)
        n = CASES[case][0]
        save(folder/f"{case}-{seed}.json",dict(case=case, seed=seed, steps=steps, weights=p.tolist(),
             theoretical_iid_modes=float((1-(1-p)**n).sum()), max_modes=min(n,32), min_tv=tv_floor(p.numpy(),n),
             arms=arms, warm_seconds=warm, seconds=time.perf_counter()-started, peak_mib=measure_peak()))


def interval(d, boot):
    return np.quantile(d[boot].mean(axis=1), [.025,.975])


def report(folder, seeds, calibration):
    lines = ["# 无噪声环图态配对拆解", "",
             "主要比较固定为 32 个等权粒子对 32 个等权目标，160 步。模式越多越好，分布误差 TV 越低越好。"]
    if calibration:
        lines.append("本目录为单种子校验，其余条件缩短至 24 步，不能据此作跨种子结论。")
    summaries, contrasts, records = [], [], []
    for case in CASES:
        groups = [json.loads((folder/f"{case}-{s}.json").read_text(encoding="utf8")) for s in seeds]
        boot = np.random.default_rng(911).integers(len(seeds), size=(16000,len(seeds)))
        values = {}
        lines += ["", f"## {CASE_NAMES[case]}", "",
                  f"实际运行 {groups[0]['steps']} 步。粒子数最多能覆盖 {groups[0]['max_modes']} 个模式，"
                  f"可达到的最低 TV 为 {groups[0]['min_tv']:.3f}。有放回首抽的理论平均覆盖为 {groups[0]['theoretical_iid_modes']:.2f} 个。", "",
                  "|方法|首步实际指派模式数¹|末步模式数|末步 TV|超出首次指派的末步模式数¹|首步执行救援的种子|",
                  "|---|---:|---:|---:|---:|---:|"]
        for arm in ARMS:
            by_seed = []
            for r in groups:
                a = r["arms"][arm]
                last, first = a["curve"][-1], a["first"]
                assigned = set(first["ids"])
                final = set(last["recovered_ids"])
                row = dict(case=case, arm=arm, seed=r["seed"], modes=last["modes"], tv=last["tv"],
                           first_assigned=len(assigned) if assigned else None, first_action=first["action"],
                           gained=len(final-assigned) if assigned else None, lost=len(assigned-final) if assigned else None,
                           weight_tv_floor=r["min_tv"], excess_tv=last["tv"]-r["min_tv"],
                           fidelity=last["best_fidelity"], first_raw_rms=first["raw_rms"],
                           first_floor=first["floor"], rescues=a["counts"].get("rescue",0), scales=a["counts"].get("scale",0))
                for point in a["curve"]:
                    if point["step"] in (32,64):
                        row[f"modes_at_{point['step']}"] = point["modes"]
                records.append(row)
                by_seed.append(row)
            metrics = [m for m in ("modes","tv","modes_at_32","modes_at_64") if m in by_seed[0]]
            values[arm] = {m:np.array([r[m] for r in by_seed]) for m in metrics}
            valid = [r for r in by_seed if r["first_assigned"] is not None]
            avg = lambda m: float(np.mean([r[m] for r in valid])) if valid else None
            assigned, gained = avg("first_assigned"), avg("gained")
            display = lambda x: "—" if x is None else f"{x:.2f}"
            modes, tv = (float(values[arm][m].mean()) for m in ("modes","tv"))
            rescues = sum(r["first_action"]=="rescue" for r in by_seed)
            summaries.append(dict(case=case, arm=arm, modes=modes, tv=tv, first_assigned=assigned,
                                  final_new=gained, first_target_draw_seeds=len(valid), first_rescue_seeds=rescues))
            lines.append(f"|{NAMES[arm]}|{display(assigned)}|{modes:.2f}|{tv:.4f}|{display(gained)}|{rescues}/{len(seeds)}|")
        for left,right in COMPARISONS:
            for metric in values[left]:
                delta = values[left][metric]-values[right][metric]
                lo,hi = interval(delta,boot)
                contrasts.append(dict(case=case,left=left,right=right,metric=metric,mean_delta=delta.mean(),
                                      ci_low=lo,ci_high=hi,paired_seeds=len(seeds)))
        if case == "base":
            bal, iid, ar = (values[m]["modes"] for m in ("guard_balanced","guard_iid","ar"))
            diff = bal-iid
            lo,hi = interval(diff,boot)
            ci = "" if calibration else f"（配对 95% 区间 [{lo:.2f}, {hi:.2f}]）"
            lines += ["", f"完整修正只改变配对，末步的模式数差（均衡减有放回）为 {diff.mean():+.2f}{ci}。"]
            for at in (32,64):
                metric = f"modes_at_{at}"
                gap = values["guard_balanced"][metric]-values["guard_iid"][metric]
                lines.append(f"第 {at} 步的平均覆盖为均衡 {values['guard_balanced'][metric].mean():.2f}、"
                             f"有放回 {values['guard_iid'][metric].mean():.2f}，差 {gap.mean():+.2f} 个。")
            denominator = (bal-ar).mean()
            if denominator > 0:
                share = diff.mean()/denominator
                lines.append(f"按平均模式数计算，切换配对损失了均衡版相对原版优势的 {share:.1%}。"
                             "这个比例只解释此配置在第 160 步的模式数。")
    lines += ["", "¹ 首步未抽取目标时留空。有指派的种子才进入对应列的平均。gained 和 lost 分别统计最终新增和丢失的目标标签。"
              "有限粒子的分布误差包含未过 0.8 保真度门槛的粒子。非均匀权重可能自行解除原始对称卡点，应结合同表救援次数解读。",
              "", "paired.csv 给出配对差及逐项 bootstrap 区间。seeds.csv 给出每个种子的结果，组 JSON 保存目标标签、步长、模式计数与检查点。"]
    write_csv(folder/"summary.csv",summaries)
    write_csv(folder/"paired.csv",contrasts)
    write_csv(folder/"seeds.csv",records)
    tmp = folder/"report.tmp"
    tmp.write_text("\n".join(lines)+"\n",encoding="utf8")
    tmp.replace(folder/"report.md")


def run(workers, calibration):
    seeds = (CAL_SEED,) if calibration else SEEDS
    name = "calibration" if calibration else "full"
    folder = ROOT/"results"/f"graph-pairing-{name}-{KEY}"
    folder.mkdir(parents=True,exist_ok=True)
    print(f"Output: {folder}",flush=True)
    with FileLock(str(folder/"active.lock"),timeout=0):
        jobs = [(case,s) for s in seeds for case in CASES]
        todo = [(c,s) for c,s in jobs if not (folder/f"{c}-{s}.json").exists()]
        progress = Progress(len(jobs)-len(todo),len(jobs))
        progress.show("starting graph-state comparisons")
        steps = {c:24 if calibration and c!="base" else STEPS for c in CASES}
        save(folder/"protocol.json",dict(cases=CASES, seeds=seeds, steps=steps, arms=ARMS, epsilon=EPSILON,
             temperatures=TEMPERATURES, angle_step=ANGLE_STEP, mode_fidelity=.8, workers=workers, shots=0,
             primary="base guard_balanced minus guard_iid, final number of modes; secondary TV",
             quantum_state="5-qubit cycle graph basis, weighted full-batch drift, complex128"))
        pool = ProcessPoolExecutor(max_workers=workers)
        try:
            queue, active = iter(todo), {}
            while True:
                while len(active)<workers:
                    job = next(queue,None)
                    if job is None:
                        break
                    c,s = job
                    active[pool.submit(run_group,folder,c,s,steps[c],calibration)] = f"{c}/{s}"
                if not active:
                    break
                done,_ = wait(active,timeout=.5,return_when=FIRST_COMPLETED)
                for future in done:
                    future.result()
                    del active[future]
                    progress.done += 1
                progress.show("active " + ", ".join(active.values()))
            report(folder,seeds,calibration)
            if todo:
                save(folder/"timing.json",dict(session_seconds=time.perf_counter()-progress.start,workers=workers,
                     previously_done=progress.start_done,groups_this_session=len(todo)))
            progress.show("complete",final=True)
            print(folder/"report.md",flush=True)
        except BaseException as exc:
            progress.show(f"stopped ({type(exc).__name__}); completed groups saved",final=True)
            raise
        finally:
            pool.shutdown(wait=True,cancel_futures=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,choices=range(1,5),default=3)
    parser.add_argument("--calibrate",action="store_true")
    args = parser.parse_args()
    run(args.workers,args.calibrate)
