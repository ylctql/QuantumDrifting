"""NATIVE-033. Independent-panel inner products and nested training replicates."""
from itertools import product

from paired_regions import d, features, io, np, pair, require, rng_for


def score(cfg, tid, weights):
    """Ordered as P+/P-, then Q+/Q- in (start,repeat) order. Never used by training."""
    n = cfg["n"]
    w = [*pair.teachers(cfg["teacher_seed"], n, tid), *weights]
    seed = (cfg["seed"], n, tid, 611)

    def draw(size, j):
        return features(rng_for(*seed, j).random((size, 3)), 4)

    def bank(j):
        p, q = draw(cfg["panel"], j), draw(cfg["panel"], j+2)
        return [p @ a if i < 2 else q @ a for i, a in enumerate(w)]

    left, right = bank(0), bank(1)
    cross = [[d.heldout(x, y, n, False) for y in right] for x in left]
    z = draw(cfg["probe"], 4)
    return dict(cross=cross, probe=[pair.probe(z @ a, n) for a in w])


def components(g, starts, repeats):
    """Raw inner products, not ratios. Exclude all within-start pairs from U."""
    q = g[1:, 1:]
    ids = np.repeat(np.arange(starts), repeats)
    same = ids[:, None] == ids
    w = q[same & ~np.eye(len(q), dtype=bool)].mean()
    u = q[~same].mean()
    h = q.diagonal().mean()
    # Directly pool all students, as a check on the nested ANOVA weights.
    require(abs(q.mean() - (u+(w-u)/starts+(h-w)/(starts*repeats))) < 1e-10,
            "Nested pooling identity failed")
    return dict(L=g[0, 0], N=g[0, 1:].mean(), H=h, W=w, U=u, pooled=q.mean())


def row(cfg, result):
    c = np.asarray(result["cross"])
    z = np.asarray(result["probe"])
    m = 1+cfg["starts"]*cfg["repeats"]
    require(c.shape == (2*m, 2*m) and z.shape == (2*m,) and np.all((c >= 0) & (c <= 1))
            and np.all(abs(z) <= 1), "Invalid panel")
    s = (c+c.T)/2
    g = s[::2, ::2]+s[1::2, 1::2]-s[::2, 1::2]-s[1::2, ::2]
    out = components(g, cfg["starts"], cfg["repeats"])
    i = np.arange(2, 2*m)
    norm = s[i, i]+s[i % 2, i % 2]
    require(np.all(norm > 0), "Undefined R")
    dist = norm-2*s[i, i % 2]
    out.update(D=dist.mean(), R=(dist/norm).mean(), teacher_probe=z[0]-z[1],
               student_probe=(z[2::2]-z[3::2]).mean())
    return {k: float(v) for k, v in out.items()}


def ratios(x, starts, repeats):
    l, n, h, w, u, pool = (x[k] for k in ("L", "N", "H", "W", "U", "pooled"))
    j = n/l
    b, i, t = 1-2*j+u/l, (w-u)/l, (h-w)/l
    e = 1-2*j+h/l
    mix = 1-2*j+pool/l
    require(np.allclose(e, b+i+t, atol=1e-10, rtol=0) and
            np.allclose(mix, b+i/starts+t/(starts*repeats), atol=1e-10, rtol=0),
            "Error decomposition failed")
    return dict(J=j, H_over_L=h/l, U_over_L=u/l, B=b, I=i, T=t, V=i+t,
                delta=i+t-b, E=e, along=(1-j)**2, orthogonal=u/l-j*j,
                independent2=b+(i+t)/2, independent6=b+(i+t)/6, nested=mix,
                **{k: x[k] for k in ("D", "R", "teacher_probe", "student_probe")})


def site_p(nums):
    # At most 16 pairs. One sign for the entire vector of repeats of a teacher pair.
    signs = 1.-2.*((np.arange(2**len(nums))[:, None] >> np.arange(len(nums))) & 1)
    return float(np.mean(abs(signs @ nums) >= abs(nums.sum())-1e-13))


def interval(cfg, values):
    lo, hi = np.quantile(values[1:], cfg["interval"])
    return dict(value=float(values[0]), low=float(lo), high=float(hi))


def summarize(cfg, rows):
    k = cfg["teachers"]
    idx = rng_for(cfg["bootstrap_seed"]).integers(k, size=(cfg["bootstrap"], k))
    all_arms = {}
    for arm in cfg["arms"]:
        data = [rows[t, arm] for t in range(k)]
        x = {name: np.array([r[name] for r in data]) for name in data[0]}
        if arm == "site1":
            p = site_p(x["N"])
        means = {name: np.r_[v.mean(), v[idx].mean(axis=1)] for name, v in x.items()}
        if means["L"].min() <= cfg["floor"]:
            return dict(decision="insufficient_gap", min_L=float(means["L"].min()), arms={})
        theta = ratios(means, cfg["starts"], cfg["repeats"])
        all_arms[arm] = {key: interval(cfg, v) for key, v in theta.items()}
    primary = all_arms["local1"]
    delta = primary["delta"]
    if p < cfg["site_guard"]:
        decision = "inspect_site"
    elif delta["low"] > 0:
        decision = "variance"
    elif delta["high"] < 0:
        decision = "bias"
    else:
        decision = "inconclusive"
    return dict(decision=decision, site_p=p, arms=all_arms, min_L=float(means["L"].min()),
                floor_at_least_one=primary["B"]["low"] >= 1)


DECISIONS = dict(insufficient_gap="教师分离度不足，停止解释",
                 inspect_site="定点负对照异常，须核查后再解释",
                 variance="训练方差占优，优先研究降方差",
                 bias="可重复偏差平方占优，优先诊断方向和幅度",
                 inconclusive="区间含零，主次未决")


def report_text(report):
    sums = report["resources"]
    lines = ["# NATIVE-033 · 十比特跨区关联复训", "",
             "开发集有限副本模拟，复用 032 教师。签名 `"+report["signature"]+"`。",
             "", "**"+DECISIONS[report["decision"]]+"。**", "",
             f'{sums["trajectories"]} 条轨迹，教师正向 {sums["teacher"]:,}，学生正向 '
             f'{sums["student"]:,}，查询逆及 Bell 读出各 {sums["inverse"]:,}，'
             f'含未完成更新的 {sums["tail"]:,} 次读数。', ""]
    if report["arms"]:
        lines += [f'定点交换检验 p = {report["site_p"]:.5f}。以下为点估计及教师对重抽 95% 区间。', "",
                  "| 量 | 跨点 α=1 | 跨点 α=0 | 定点 α=1 |", "|---|---:|---:|---:|"]
        for key, label in [("J","投影 J"), ("E","单次相对误差 E"), ("B","偏差平方 B"),
                           ("along","平行偏差平方"), ("orthogonal","正交偏差平方"),
                           ("I","初值方差 I"), ("T","初值给定后的训练方差 T"),
                           ("V","总方差 V"), ("delta","主量 V−B"),
                           ("independent2","独立平均 2 次的期望误差"),
                           ("independent6","独立平均 6 次的期望误差"),
                           ("nested","本次 3×2 混合误差"), ("D","配对 D"), ("R","配对 R"),
                           ("teacher_probe","教师端点差"), ("student_probe","学生端点差")]:
            vals = [report["arms"][a][key] for a in ("local1", "local0", "site1")]
            lines.append("| "+label+" | "+" | ".join(
                "{value:.4f} [{low:.4f}, {high:.4f}]".format(**v) for v in vals)+" |")
        lines += ["", "B 是保持同一训练分布时独立等权平均的极限误差。"
                  "T 含门序、查询、源抽样、筛选与读数。各分量估计允许出现负值。"
                  "主量仅看跨点 α=1。该诊断不能证明全分布收敛、标度或偏差成因。"]
        if report["floor_at_least_one"] and report["decision"] != "inspect_site":
            lines += ["", "B 的区间下界不小于 1，单靠平均不足以优于零差向量。"]
    return ("\n".join(lines)+"\n").encode("utf-8")


def old_bounds(cfg):
    """Post-hoc sensitivity calculation. No old fits or panels in the new statistic."""
    src = io.ROOT/"results/NATIVE-032/residual.json"
    digest = io.digest(src.read_bytes())
    require(digest == "89778b78135c2cc0c353c72044322feca3020ee2a72e0f818fa3211708c24f94",
            "032 residual archive changed")
    pairs = io.read(src)["pairs"]
    result = {}
    for n, arm in product((6, 10), cfg["arms"]):
        data = [r for r in pairs if r["n"] == n and r["mode"]+str(r["alpha"]) == arm]
        require([r["pair"] for r in data] == list(range(16)), "Missing teachers")
        x = np.array([[r[k] for k in ("N", "L", "H")] for r in data])
        idx = rng_for(cfg["bootstrap_seed"]).integers(16, size=(cfg["bootstrap"], 16))
        num, den, h = np.vstack([x.sum(0), x[idx].sum(1)]).T
        j, h = num/den, h/den
        e, lower = 1-2*j+h, (1-j)**2
        values = dict(J=j, H_over_L=h, E=e, B_min=lower, min_bias_share=lower/e,
                      max_delta=e-2*lower, U_over_L_crossover=(h+2*j-1)/2)
        result[f"{n}-{arm}"] = {k: interval(cfg, v) for k, v in values.items()}
    return dict(source_sha256=digest, descriptive_only=True, plug_in=result)
