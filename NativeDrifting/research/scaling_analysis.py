"""Predeclared grouped likelihood and independent-size forecasts for NATIVE-023."""
import math
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr

FORMS = ("linear", "power", "exp")


def hit(scores, eps):
    # Index 0 denotes the second snapshot, the first possible confirmation.
    ok = np.max(scores, axis=1) <= eps
    pair = np.flatnonzero(ok[1:] & ok[:-1])
    return int(pair[0]) if len(pair) else None


def median_bin(p):
    ix = np.flatnonzero(np.cumsum(p)[:-1] >= .5-1e-12)
    return int(ix[0]) if len(ix) else None


def bins(index, k):
    return np.bincount([k-1 if i is None else i for i in index], minlength=k)


def probs(theta, form, sizes, edges, grad=False):
    # log2 M(2), slope (per n for exp, fractional at n=2 for linear), log sigma.
    base, slope, ls = theta
    x = np.asarray(sizes)-2.
    if form == "linear":
        loc = base+np.log2(1+slope*x)
        dx = x/(math.log(2)*(1+slope*x))
    else:
        dx = np.log2(1+x/2) if form == "power" else x
        loc = base+slope*dx
    z = (edges[None, :]-loc[:, None])*math.exp(-ls)
    f, s = ndtr(z), ndtr(-z)
    mid = np.where(z[:, :-1] > 0, s[:, :-1]-s[:, 1:], np.diff(f, axis=1))
    p = np.maximum(np.column_stack((f[:, 0], mid, s[:, -1])), 1e-250)
    if not grad:
        return p
    pdf = np.exp(-.5*z*z)/math.sqrt(2*math.pi)
    d = -pdf*math.exp(-ls)
    jac = np.stack([d, d*dx[:, None], -z*pdf])
    return p, np.diff(jac, axis=2, prepend=0., append=0.)


def fit(counts, sizes, edges, form, initial=None):
    def cost(theta):
        p, jac = probs(theta, form, sizes, edges, True)
        return -(counts*np.log(p)).sum(), -np.sum(jac*(counts/p), axis=(1, 2))

    bound = {"linear": 30, "power": 8, "exp": 4}[form]
    bounds = [(edges[0]-6, edges[-1]+4), (0., bound), (-3., 2.)]
    start = [edges[0]+1.5, dict(linear=.8, power=1.4, exp=.38)[form], -.3]
    res = minimize(cost, start if initial is None else initial, jac=True, method="L-BFGS-B", bounds=bounds)
    if not res.success:
        res = minimize(cost, start, jac=True, method="SLSQP", bounds=bounds)
    valid = res.success and np.isfinite(res.fun) and all(
        lo+1e-5 < v < hi-1e-5 for v, (lo, hi) in zip(res.x, bounds))
    return dict(theta=res.x.tolist(), valid=bool(valid), nll=float(res.fun))


def counts_for(spec, records, sizes, rule, eps):
    return np.array([bins([hit(r[rule]["scores"], eps) for r in records if r["n"] == n],
                          len(spec["budgets"])) for n in sizes])


def freeze(spec, records):
    counts = counts_for(spec, records, spec["fit"], "qdm", spec["epsilon"])
    edges = np.log2(spec["budgets"][1:])
    out = {}
    for form in FORMS:
        result = fit(counts, spec["fit"], edges, form)
        p = probs(result["theta"], form, spec["predict"], edges)
        out[form] = dict(**result, probabilities=p.tolist(),
                         predicted_bins=[median_bin(v) for v in p])
    return dict(fit=spec["fit"], predict=spec["predict"], counts=counts.tolist(),
                budgets=spec["budgets"][1:], models=out)


def interval(values):
    return np.percentile(values, [2.5, 97.5]).tolist() if len(values) else [None, None]


def compare(spec, records, lock):
    # The multinomial resample is the empirical bootstrap within each n.
    k = len(spec["budgets"])
    train = np.asarray(lock["counts"])
    test = counts_for(spec, records, spec["predict"], "qdm", spec["epsilon"])
    target = [median_bin(c/c.sum()) for c in test]
    rng = np.random.default_rng(spec["bootstrap_seed"])
    results = {}
    for form, model in lock["models"].items():
        p = np.array(model["probabilities"])
        delta = [None if x is None or y is None else x-y
                 for x, y in zip(model["predicted_bins"], target, strict=True)]
        results[form] = dict(mean_logp=float((test*np.log(p)).sum()/test.sum()),
                             errors=delta, close=all(v is not None and abs(v) <= 1 for v in delta))
    power, exp = (lock["models"][f] for f in ("power", "exp"))
    diff = np.log(power["probabilities"])-np.log(exp["probabilities"])
    alphas, gaps = [], []
    edges = np.log2(spec["budgets"][1:])
    for _ in range(spec["bootstrap"]):
        row = np.array([rng.multinomial(c.sum(), c/c.sum()) for c in train])
        if power["valid"]:
            trial = fit(row, spec["fit"], edges, "power", power["theta"])
            if trial["valid"]:
                alphas.append(trial["theta"][1])
        row = np.array([rng.multinomial(c.sum(), c/c.sum()) for c in test])
        if row.shape[1] != k:
            raise ValueError("Inconsistent budget grid")
        gaps.append((row*diff).sum()/row.sum())
    lo, hi = interval(alphas)
    left, right = interval(gaps)
    flags = []
    for n in spec["fit"]+spec["predict"]:
        sub = [r["diag"] for r in records if r["n"] == n]
        if np.mean([max(d["initial"]) <= spec["epsilon"] for d in sub]) >= .25:
            flags.append(f"initial-{n}")
        if np.mean([max(d["oracle"]) > spec["epsilon"] for d in sub]) > .25:
            flags.append(f"oracle-{n}")
        unit = np.mean([d["sweep"]["inverse"] for d in sub])/(6*n-2)
        if not 640*.95 <= unit <= (512+128*math.exp(2))*1.05:
            flags.append(f"billing-{n}")
    if any(median_bin(c/c.sum()) is None for c in np.vstack([train, test])):
        flags.append("unobserved-median")
    if not all(x["valid"] for x in lock["models"].values()):
        flags.append("degenerate-fit")
    if len(alphas) < .90*spec["bootstrap"]:
        flags.append("unstable-bootstrap")
    if flags:
        decision = "inconclusive"
    elif lo >= .75 and hi <= 2 and results["power"]["close"] and left > 0:
        decision = "moderate-power"
    elif results["exp"]["close"] and right < 0:
        decision = "exponential-favored"
    elif hi < .75 or lo > 2 or not results["power"]["close"]:
        decision = "power-missed"
    else:
        decision = "inconclusive"
    return dict(decision=decision, flags=flags, test_counts=test.tolist(), actual_bins=target,
                scores=results, alpha=power["theta"][1], alpha95=[lo, hi], valid_draws=len(alphas),
                gap=float((test*diff).sum()/test.sum()), gap95=[left, right])


def wilson(count, n):
    z = 1.95996398454
    p = count/n
    center, scale = p+z*z/(2*n), z*math.sqrt((p*(1-p)+z*z/(4*n))/n)
    return [(center-scale)/(1+z*z/n), (center+scale)/(1+z*z/n)]


def pooled(bills):
    out = {k: sum(b[k] for b in bills) for k in
           ("teacher", "student", "inverse", "teacher_cx", "student_cx", "bell_cx", "rejected")}
    out.update(max_replay=max(b["max_replay"] for b in bills),
               handles=np.sum([b["handles"] for b in bills], axis=0).tolist(),
               over_cap=np.sum([b["over_cap"] for b in bills], axis=0).tolist())
    return out


def summarize(spec, records, lock):
    budgets = spec["budgets"]
    stats = compare(spec, records, lock)
    ds = [r["diag"] for r in records]
    out = dict(comparison=stats, diagnostics=pooled([d[k] for d in ds for k in ("sweep", "frozen")]),
               training=pooled([r[k]["executed"] for r in records for k in ("qdm", "ot")]), sizes={})
    out["score_events"] = 2*spec["panel"]*sum(3+len(r["ot"]["scores"])+len(r["qdm"]["scores"])
                                              for r in records)+2*spec["normalizer_pairs"]*len(records)
    for n in spec["fit"]+spec["predict"]:
        rows = [r for r in records if r["n"] == n]
        d = [r["diag"] for r in rows]
        m = 6*n-2
        def avg(key):
            return float(np.mean([r[key] for r in d]))
        shifts = np.sum([r["shifts"] for r in d], axis=0)
        noise = avg("noise")
        cell = dict(signal=avg("signal"), noise=noise, ratio=avg("signal")/noise if noise else None,
                    diagnostic_seconds=sum(r["seconds"] for r in d),
                    shift_rates=(shifts[:, 0]/shifts[:, 1]).tolist(), initial_f=avg("initial_f"),
                    initial=avg("initial"), oracle=avg("oracle"), spread=avg("spread"),
                    reads_per_gate=float(np.mean([r["sweep"]["inverse"] for r in d])/m))
        for rule in ("qdm", "ot"):
            states = [r[rule] for r in rows]
            arm = dict(bill=pooled([s["executed"] for s in states]),
                       worker_seconds=sum(s["seconds"] for s in states),
                       mean_updates=float(np.mean([s["updates"] for s in states])),
                       mean_sweeps=float(np.mean([s["updates"]/m for s in states])),
                       mean_tail=float(np.mean([s["executed"]["inverse"]-s["paid"]["inverse"] for s in states])),
                       thresholds={})
            for eps in [spec["epsilon"], *spec["secondary"]]:
                c = counts_for(spec, rows, [n], rule, eps)[0]
                cum = np.cumsum(c[:-1])
                ix = median_bin(c/len(rows))
                med = budgets[ix+1] if ix is not None else None
                arm["thresholds"][str(eps)] = dict(
                    cumulative=cum.tolist(), intervals=[wilson(int(v), len(rows)) for v in cum],
                    censored=int(c[-1]), median=med, median_per_position=med/m if med else None,
                    restricted_mean=float(c @ np.array(budgets[1:]+[budgets[-1]])/len(rows)))
            cell[rule] = arm
        out["sizes"][str(n)] = cell
    return out


def report(spec, summary, lock):
    st = summary["comparison"]
    decisions = {"inconclusive":"证据不足", "moderate-power":"支持本范围内的温和幂律",
                 "exponential-favored":"本范围内指数预测更准", "power-missed":"温和幂律预测未通过"}
    limit = f">{spec['budgets'][-1]:,}"
    def fmt(v):
        return f"{v:,}" if v is not None else limit
    def ci(bounds):
        return "不可估" if bounds[0] is None else "[%.3f, %.3f]" % tuple(bounds)
    lines = ["# NATIVE-023 共享模型的总读数标度", "",
             f"**{decisions[st['decision']]}**。开发模拟，固定生成误差门槛 {spec['epsilon']}。"
             "每位教师一条配对轨迹，过线记连续两档均通过的第二档。封顶未过线保留为右删失。",
             "", "检查项为 "+("、".join(st["flags"]) or "无异常标记")+"。",
             "", f"训练集幂指数 {st['alpha']:.3f}，95% 描述区间 {ci(st['alpha95'])}。"
             f"留出平均对数概率差为 {st['gap']:.3f}，条件区间 {ci(st['gap95'])}，正值偏向幂律。"
             "退化拟合仅供排查。", "",
             "|n|QDM 达标|QDM 中位读数|OT 达标|OT 中位读数|首轮读数/门|QDM 平均终止轮数|初始 S|自比较 S|",
             "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for n, row in summary["sizes"].items():
        q, o = (row[k]["thresholds"][str(spec["epsilon"])] for k in ("qdm", "ot"))
        count = spec["teachers"]
        lines.append(f"|{n}|{count-q['censored']}/{count}|{fmt(q['median'])}|"
                     f"{count-o['censored']}/{count}|{fmt(o['median'])}|{row['reads_per_gate']:.1f}|"
                     f"{row['qdm']['mean_sweeps']:.2f}|{row['initial']:.4f}|{row['oracle']:.4f}|")
    lines += ["", "![QDM 过线预算和达标率](scaling.png)", "",
              "## 留出尺寸预测", "", "位置函数 M 的单位为总读数，档位误差为预测减观测。"
              "曲线按小尺寸拟合，图中虚线延伸至预测区，三角表示中位预算高于上限。",
              "", "|曲线|拟合的 M(n)|按尺寸的中位读数预测|平均对数概率|档位误差|",
              "|---|---|---|---:|---:|"]
    for name, model in lock["models"].items():
        s = st["scores"][name]
        vals = [f"{n} 比特 {fmt(None if ix is None else lock['budgets'][ix])}"
                for n, ix in zip(lock["predict"], model["predicted_bins"])]
        b, v, _ = model["theta"]
        factor = {"linear":f"(1+{v:.3g}(n−2))", "power":f"(n/2)^{v:.3f}",
                  "exp":f"exp({math.log(2)*v:.3f}(n−2))"}[name]
        lines.append(f"|{name}|{2**b:,.0f} × {factor}|{'，'.join(vals)}|{s['mean_logp']:.4f}|{s['errors']}|")
    lines += ["", f"训练总读数 {summary['training']['inverse']:,}，独立诊断 {summary['diagnostics']['inverse']:,}。"
              f"精确评分使用 {summary['score_events']:,} 个事件。终止轮数含封顶轨迹。"
              "预测及区间限于本开发族和预算，不能推断渐近阶或硬件运行时间。"]
    return "\n".join(lines)+"\n"


def plot(spec, summary, lock):
    """No extrapolation beyond the observed widths. Mark missing medians explicitly."""
    from io import BytesIO
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.ticker import PercentFormatter
    from matplotlib.colors import LinearSegmentedColormap

    sizes = spec["fit"]+spec["predict"]
    outcomes = [summary["sizes"][str(n)]["qdm"]["thresholds"][str(spec["epsilon"])] for n in sizes]
    fig = Figure(figsize=(11, 4.6), dpi=155, layout="constrained")
    canvas = FigureCanvasAgg(fig)
    ax, grid = fig.subplots(1, 2, gridspec_kw={"width_ratios":[1.3, 1]})
    top = spec["budgets"][-1]
    ink = "#1a3444"
    midway = (max(spec["fit"])+min(spec["predict"]))/2
    ax.axvspan(midway, max(sizes)+.5, color="#edf2f6")
    ax.axhline(top, color="#9faab0", lw=.9, ls=":")
    for form, label, col in zip(FORMS, ["Affine", "Power", "Exponential"],
                                ["#8373ae", "#087f74", "#c45918"]):
        base, v, _ = lock["models"][form]["theta"]
        for left, right, style in [(min(sizes), max(spec["fit"]), "-"),
                                   (max(spec["fit"]), max(sizes), "--")]:
            x = np.linspace(left, right, 128)
            y = {"power":(x/2)**v, "linear":1+v*(x-2), "exp":2**(v*(x-2))}[form]
            ax.plot(x, 2**base*y, color=col, label=label if style == "-" else None, lw=2, ls=style)
    for n, row in zip(sizes, outcomes):
        ax.scatter(n, row["median"] or top, marker="o" if row["median"] else "^", color=ink,
                   s=46, edgecolor="white", lw=.8, zorder=4)
    ax.set_yscale("log", base=2)
    ax.set_ylim(spec["budgets"][0]*.8, top*1.6)
    ax.set_xlim(min(sizes)-.5, max(sizes)+.5)
    ax.set_xticks(sizes)
    ax.set(xlabel="Qubits", ylabel="Total training reads")
    ax.grid(axis="y", alpha=.22)
    ax.legend(frameon=False, ncols=3, loc="lower center", bbox_to_anchor=(.5, 1.), fontsize=9)
    ax.set_title("Median confirmed budget", loc="left", pad=35, color=ink, weight="bold")
    matrix = np.array([r["cumulative"] for r in outcomes]).T/spec["teachers"]
    cmap = LinearSegmentedColormap.from_list("success", ["#f2f5f4", "#7fcbc0", "#034844"])
    im = grid.imshow(matrix, cmap=cmap, vmin=0., vmax=1., aspect="auto", origin="lower")
    grid.axvline(len(spec["fit"])-.5, lw=1.5, color="white")
    grid.set_xticks(range(len(sizes)), sizes)
    idx = list(range(len(matrix)-1, -1, -2))
    grid.set_yticks(idx, [f"{lock['budgets'][i]:,}" for i in idx])
    grid.set(xlabel="Qubits", ylabel="Budget")
    grid.set_title("QDM success by budget", loc="left", color=ink, fontweight="bold", pad=35)
    grid.text(0., 1.035, f"{spec['teachers']} teachers per size   /   S ≤ {spec['epsilon']:.2f}",
              transform=grid.transAxes, fontsize=10, color=ink)
    fig.colorbar(im, ax=grid, format=PercentFormatter(1), shrink=.9, ticks=[0, .25, .5, .75, 1])
    for axis in (ax, grid):
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=9)
    buf = BytesIO()
    canvas.print_png(buf)
    return buf.getvalue()
