"""Teacher-clustered inference for the registered two-copy observable panel."""
import numpy as np
from scipy.optimize import brentq
from scipy.special import rel_entr
from scipy.stats import t


def interval(values,alpha=.05):
    x = np.asarray(values)
    mean = float(x.mean())
    half = float(t.isf(alpha/2,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)))
    return [mean,mean-half,mean+half]


def success_interval(gap):
    # Teacher blocks are independent. For a bounded [0,1] variable, the Bernoulli
    # KL Chernoff upper bound also applies without assuming Bernoulli observations.
    def upper(x):
        mean = float(np.mean(x))
        threshold = np.log(12/.05)/len(x)
        if mean==0:
            return -np.expm1(-threshold)
        if mean==1:
            return 1.
        def equation(q):
            return rel_entr(mean,q)+rel_entr(1-mean,1-q)-threshold
        end = np.nextafter(1.,0.)
        return brentq(equation,mean,end) if equation(end)>0 else 1.
    return [float(gap.mean()),-upper(np.maximum(-gap,0)),upper(np.maximum(gap,0))]


def hit_cost(errors,budgets,threshold):
    # Use only panels 0/1 to choose the time. Panel 2 verifies that decision once.
    valid = np.max(errors[:,:2,0],axis=1)<=threshold
    pairs = np.flatnonzero(valid[1:] & valid[:-1])
    if pairs.size:
        at = int(pairs[0])+1
        if errors[at,2,0]<=threshold:
            return budgets[at],1
    return budgets[-1],0


def aggregate(s,cells,cell_id,rows):
    n,jmax = s["confirmation_teachers"],s["paired_seeds"]
    budgets = s["budgets"]
    main_threshold = s["primary_threshold"]
    rivals = ("dense-ot","debiased-ot","physics")
    primary = {b:[] for b in rivals}
    result = {}
    for cell in cells:
        key = cell_id(cell)
        observations = [[rows[f"{key}-t{i:03d}-s{j}"] for j in range(jmax)] for i in range(n)]
        methods, matrices = {},{}
        for method in s["candidates"]:
            records = [[next(iter(o[method].values())) for o in group] for group in observations]
            err = np.array([[[p["error"] for p in fit["curve"]] for fit in group] for group in records])
            panel = err[:,:,:,2,:].mean(axis=1)
            risks = panel[:,:,0]
            paid = np.array([[fit["curve"][-1]["bill"] for fit in group] for group in records])
            thresholds = {}
            for eps in s["thresholds"]:
                hits = np.array([[hit_cost(row,budgets,eps) for row in group] for group in err])
                by_teacher = hits.mean(axis=1)
                at = [[records[i][j]["curve"][budgets.index(int(cost))]["bill"] for j,(cost,ok) in enumerate(group)]
                      for i,group in enumerate(hits)]
                thresholds[str(eps)] = dict(restricted_cost=interval(by_teacher[:,0]),
                                             success=interval(by_teacher[:,1]),verified_hits=int(hits[:,:,1].sum()),
                                             mean_bill_at_hit_or_cap=np.mean(at,axis=(0,1)).tolist())
                if eps==main_threshold:
                    matrices[method] = by_teacher
            gains = risks[:,:-1]-risks[:,1:]
            # Simultaneous across two late gains for this method and cell.
            tail = [interval(g,.025) for g in gains[:,-2:].T]
            margin = s["plateau_margin"]
            if all(lo>=-margin and hi<=margin for _,lo,hi in tail):
                status = "平台"
            elif tail[-1][1]>margin:
                status = "仍在改善"
            elif tail[-1][2]<-margin:
                status = "误差回升"
            else:
                status = "边界未定"
            methods[method] = dict(thresholds=thresholds,
                audit_joint_curve=[interval(x) for x in risks.T],
                covariance_curve=panel[:,:,1].mean(axis=0).tolist(),
                single_probe_curve=panel[:,:,2].mean(axis=0).tolist(),
                last_two_doubling_gains=tail,convergence=status,
                mean_simulator_fit_seconds=float(np.mean([o["_seconds"][method+"/"+next(iter(o[method]))]
                                                     for group in observations for o in group])),
                final_mean_bill=paid.mean(axis=(0,1)).tolist())
        for rival in rivals:
            if cell[1]!="offset":
                primary[rival].append(matrices["qdm"]-matrices[rival])
        result[key]=dict(signal_rms=interval([group[0]["signal"] for group in observations]),
                         oracle_feasible_k_rmse=interval([group[0]["oracle_k"] for group in observations]),
                         shared_initial_rmse=interval([np.mean([o["initial_joint"] for o in group])
                                                       for group in observations]),
                         paid_covariance_power=interval([np.mean([o["paid_covariance_power"] for o in group])
                                                         for group in observations]),
                         methods=methods,paired_cost_difference={r:interval((matrices["qdm"]-matrices[r])[:,0])
                                                               for r in rivals})
    tests = {}
    for r,differences in primary.items():
        block = np.mean(differences,axis=0)
        # A two-sided Bonferroni interval is conservative for each directional decision.
        cost = interval(block[:,0],.05/6)
        success = success_interval(block[:,1])
        tests[r] = dict(cost_difference=cost,success_difference=success,
                        passed=bool(cost[2]<0 and success[1]>-.05))
    return dict(budgets=budgets,threshold=main_threshold,teachers=n,seeds=jmax,cells=result,
                primary=tests,primary_passed=all(v["passed"] for v in tests.values()))


def render(result):
    text = ["# 可重放无序多体态的独立比较","","每格列出主阈值通过独立复核的次数、截断平均教师调用及末端收敛判断。黑体为该条件有成功案例且截断平均成本最低的方法。预测用影子法无法交付量子态。","",
            "| 条件 | QDM | 稠密 OT | 去偏小批 OT | 同核 MMD | 物理拟合 | 影子预测 |",
            "|---|---|---|---|---|---|---|"]
    for key,cell in result["cells"].items():
        entries = []
        arms = cell["methods"]
        vals = {m:v["thresholds"][str(result["threshold"])] for m,v in arms.items()}
        best = min((v["restricted_cost"][0] for v in vals.values() if v["verified_hits"]),default=None)
        for m in ("qdm","dense-ot","debiased-ot","mmd","physics","shadow"):
            v = vals[m]
            num = result["teachers"]*result["seeds"]
            item = f"{v['verified_hits']}/{num} · {v['restricted_cost'][0]:,.0f} · {arms[m]['convergence']}"
            entries.append("**"+item+"**" if v["verified_hits"] and v["restricted_cost"][0]==best else item)
        text.append("| "+" | ".join([key,*entries])+" |")
    text += ["","## 汇总判据","","复杂两族等权，三个对手各检验成本和成功率，共六项同时区间。负成本差表示 QDM 较省。","",
             "| 对手 | 成本差 [区间] | 成功率差 [区间] | 达到双判据 |","|---|---:|---:|---|"]
    for r,data in result["primary"].items():
        def fmt(v):
            return f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"
        text.append(f"| {r} | {fmt(data['cost_difference'])} | {fmt(data['success_difference'])} | {data['passed']} |")
    plan = result["sample_size_plan"]
    text += ["",f"每条件 {result['teachers']} 位确认教师，每位 {result['seeds']} 个种子。规划需要 {plan['unbounded_request']} 位，实际采用 {plan['teachers']} 位。"]
    if plan["planning_cap_binds"]:
        text.append("规划需求超过了预定上限。功效可能不足，结论以实际区间为准。")
    text += ["","## 初值、表示能力与同事件信号","",
             "| 条件 | 共同初始 RMSE | 已知真分布时一个可行 K 分支的 RMSE | 付费估计的协方差信号功率 [95% 区间] |",
             "|---|---:|---:|---:|"]
    for key,cell in result["cells"].items():
        val,lo,hi = cell["paid_covariance_power"]
        text.append(f"| {key} | {cell['shared_initial_rmse'][0]:.5f} | {cell['oracle_feasible_k_rmse'][0]:.5f} | {val:.3g} [{lo:.3g}, {hi:.3g}] |")
    text += ["","## 收敛曲线","","第三个面板的联合概率 RMSE。区间、协方差和单探针曲线保存在 comparison.json。","",
             "| 条件 | 方法 | "+" | ".join(map(str,result["budgets"]))+" |",
             "|---|---|"+"---:|"*len(result["budgets"])]
    for key,cell in result["cells"].items():
        for m,v in cell["methods"].items():
            text.append("| "+" | ".join([key,m,*[f"{x[0]:.5f}" for x in v["audit_joint_curve"]]])+" |")
    return "\n".join(text)+"\n"
