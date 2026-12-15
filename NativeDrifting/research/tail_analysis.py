"""Three nested variance components, matched endpoint tests, NATIVE-034."""
from repeat_regions import analysis as prev, np, require, rng_for


def components(g):
    """Eight students in (start, schedule, draw) order. Use all unordered pairs."""
    i, j = np.triu_indices(8, 1)
    v = g[1:, 1:][i, j]
    u = v[i//4 != j//4]                         # independent starts
    w = v[(i//4 == j//4) & (i//2 != j//2)]     # independent schedules
    z = v[i//2 == j//2]                         # independent sources & readouts
    require((len(u), len(w), len(z)) == (16, 8, 4), "Invalid replicate layout")
    return dict(U=float(u.mean()), W=float(w.mean()), Z=float(z.mean()))


def row(cfg, state):
    raw = prev.row(cfg, state)
    c = np.asarray(state["cross"])
    s = (c+c.T)/2
    g = s[::2, ::2]+s[1::2, 1::2]-s[::2, 1::2]-s[1::2, ::2]
    split = components(g)
    require(abs(raw["U"]-split["U"]) < 1e-10 and
            abs(raw["W"]-(2*split["W"]+split["Z"])/3) < 1e-10, "Wrong nesting")
    return {**raw, **split}


def metrics(m):
    l, n, h, u, w, z = (m[k] for k in ("L", "N", "H", "U", "W", "Z"))
    j = n/l
    i, s, a = (w-u)/l, (z-w)/l, (h-z)/l
    v, b, e = (h-u)/l, 1-2*j+u/l, 1-2*j+h/l
    require(np.max(abs(e-b-i-s-a)) < 1e-10 and
            np.max(abs(1-2*j+m["pooled"]/l-(b+i/2+s/4+a/8))) < 1e-10, "Variance identity")
    return dict(J=j, I=i, S=s, A=a, V=v, B=b, E=e, along=(1-j)**2,
                orthogonal=u/l-j*j, A_minus_S=a-s, D=m["D"], R=m["R"],
                teacher_probe=m["teacher_probe"], student_probe=m["student_probe"])


def decide(cfg, change, projected, p):
    if min(p.values()) < cfg["site_guard"]/len(cfg["outputs"]):
        return "inspect_site"
    # All signed so that strictly positive margins favor acceptance.
    rules = [(change["V"], -1, 0), (change["E"], -1, 0), (projected, 1, 0),
             (change["J"], 1, cfg["j_margin"]), (change["R"], -1, cfg["r_margin"])]
    bounds = [sorted(sign*d[k]+margin for k in ("low", "high")) for d, sign, margin in rules]
    if all(low > 0 for low, high in bounds):
        return "supported"
    if any(high <= 0 for low, high in bounds):
        return "unsupported"
    return "inconclusive"


def summarize(cfg, rows):
    n = cfg["teachers"]
    idx = rng_for(cfg["bootstrap_seed"]).integers(n, size=(cfg["bootstrap"], n))
    def intervals(theta):
        return {k: prev.interval(cfg, x) for k, x in theta.items()}

    p, result = {}, {}
    for arm in cfg["arms"]:
        by_output = {}
        for name in cfg["outputs"]:
            cases = [rows[t, arm, name] for t in range(n)]
            x = {k: np.array([r[k] for r in cases]) for k in cases[0]}
            if arm == "site1":
                p[name] = prev.site_p(x["N"])
            m = {k: np.r_[v.mean(), v[idx].mean(axis=1)] for k, v in x.items()}
            if arm == "local1" and name == "half":
                denominator = m["L"]
            require(np.array_equal(m["L"], denominator), "Mismatched teacher panels")
            if denominator.min() <= cfg["floor"]:
                return dict(decision="insufficient_gap", min_L=float(denominator.min()), arms={})
            by_output[name] = metrics(m)
        for new, old in (("average","last"), ("last","half")):
            by_output[new+"_minus_"+old] = {k: v-by_output[old][k] for k,v in by_output[new].items()}
        result[arm] = {name: intervals(x) for name, x in by_output.items()}
    main = result["local1"]
    decision = decide(cfg, main["average_minus_last"], main["average"]["J"], p)
    out = dict(decision=decision, site_p=p, min_L=float(denominator.min()), arms=result)
    if decision != "inspect_site":
        budget = main["last_minus_half"]
        residual = main["last"]["A_minus_S"]
        out.update(later_improvement=budget["J"]["low"] > 0 and budget["B"]["high"] < 0,
                   larger_source=("events" if residual["low"] > 0 else
                                  "schedule" if residual["high"] < 0 else "uncertain"))
    return out


LABELS = dict(supported="支持后半程参数平均", unsupported="不支持后半程参数平均",
              inconclusive="效果未决", inspect_site="定点对照异常，需要核查",
              insufficient_gap="教师分离度不足")


def report_text(report):
    r = report["resources"]
    lines = ["# NATIVE-034 · 后半程参数平均的等读数检验", "",
             "**"+LABELS[report["decision"]]+"。**  十比特开发集有限副本模拟。",
             "", f'训练 {r["trajectories"]} 条，教师正向 {r["teacher"]:,}，学生正向 {r["student"]:,}，'
             f'逆查询和 Bell 读出各 {r["inverse"]:,} 次，含末批 {r["tail"]:,} 次。', "",
             "签名 `"+report["signature"]+"`。"]
    if not report["arms"]:
        return ("\n".join(lines)+"\n").encode()
    lines += ["", "同一轨迹只训练一次，比较三种取值。表内为点估计及教师对重抽 95% 区间。"
              "差值先配对再取区间。J 越接近 1 越好，E、R 越低越好。",
              "", "定点交换检验 p 值依次为 "+"，".join(
                  f"{report['site_p'][key]:.5f}" for key in ("half","last","average"))+"。"]
    for arm, title in [("local1","跨点 α=1"), ("site1","定点 α=1")]:
        lines += ["", "## "+title, "",
                  "|指标|半程|末次|后半程平均|平均减末次|末次减半程|", "|---|---:|---:|---:|---:|"]
        for key, label in [("E","总误差"),("V","总方差"),("J","配对投影"),("R","自身目标相对误差"),
                           ("B","偏差平方"),("I","初值方差"),("S","门序与查询方差"),
                           ("A","固定调度后方差"),("A_minus_S","A 减 S"),("along","幅度缺口平方"),
                           ("orthogonal","正交偏差平方"),("D","自身目标距离")]:
            values = [report["arms"][arm][k][key] for k in
                      ("half","last","average","average_minus_last","last_minus_half")]
            lines.append("| "+label+" | "+" | ".join(
                "{value:.4f} [{low:.4f}, {high:.4f}]".format(**v) for v in values)+" |")
    if "larger_source" in report:
        lines += ["", {"events":"固定调度后仍有的波动较大。", "schedule":"门序和查询的贡献较大。",
                      "uncertain":"两类波动的主次未决。"}[report["larger_source"]],
                  "半程到末次，投影增强且偏差平方下降。" if report["later_improvement"] else
                  "没有同时确认半程到末次的投影增强和偏差平方下降。"]
    lines += ["", "只有跨点平均与末次的比较用于主判断。固定调度后方差还包含事件抽样、筛选、读数和后续轨迹分叉。"
              "半程到末次的变化只说明本预算范围内的表现，不能据此证明长期偏差的来源。"]
    return ("\n".join(lines)+"\n").encode("utf-8")
