"""NATIVE-036 design checks only. Read published totals and use tiny exact ensembles."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
from distill_circuits import I, X, Y, Z, overlaps
from shared_circuits import CELLS


def check(condition, message):
    if not condition:
        raise ValueError(message)


def budget(cfg):
    t, s, b = cfg["teacher"], cfg["student"], cfg["budget"]
    n = t["qubits"]
    check(CELLS[t["cell"]] == ("bank", n) and t["modes"] == 4 and t["layers"] == 8, "教师定义")
    check(len(set(cfg["seeds"].values())) == len(cfg["seeds"]), "随机流重叠")
    grid = cfg["teacher_grid"]
    check(grid == sorted(set(grid)) and grid[0] == 0 and grid[-1] == cfg["teacher_cap"], "教师截面")
    check(0 < min(cfg["total_grid"]) <= max(cfg["total_grid"]) <= grid[-1] <= cfg["total_cap"], "预算")
    shifted = 2 * cfg["shots_per_sign"]
    uses = max(cfg["screen"]["max"], cfg["queries"] * cfg["ot_shots_per_entry"]) + shifted
    check(uses <= cfg["uses_per_event_max"], "单事件上限")
    tune = cfg["tune_teachers"] * cfg["tune_starts"] * len(cfg["rate_and_multiplier"])
    dev = cfg["eval_teachers"] * cfg["eval_starts"]
    paths = len(cfg["methods"]) * (tune + dev)
    points = paths * (len(grid) + len(cfg["total_grid"]))
    draws = points * cfg["score"]["panels"] * cfg["score"]["student_draws"]
    check(b == dict(paths=paths, teacher_forwards_max=paths * grid[-1],
                    reads_max=paths * cfg["total_cap"], scored_snapshots_max=points,
                    student_score_draws_max=draws), "轨迹或评分预算")
    cx = [2 * (n - 1) * obj["layers"] for obj in (t, s)]
    print(f"设计上限　{paths} 条，教师 {b['teacher_forwards_max']:,} 次，总读数 {b['reads_max']:,}，"
          f"{points:,} 个快照，评分抽取学生 {draws:,} 次。教师/学生逻辑 CX {cx[0]}/{cx[1]}。")


def prior_cost():
    path = ROOT / "runs/NATIVE-028/0e8fe60f5902d5b8/resources.csv"
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["stage"] == "eval" and r["cap"] == "262144"]
    check(sorted(r["method"] for r in rows) == ["exp", "qdm"], "028 主档")
    cost = {}
    for r in rows:
        count = int(r["paths"])
        p, q = int(r["teacher"]), int(r["student"])
        check(count == 13440 and p + q == int(r["total"]) == count * 262144, "028 总账")
        cost[r["method"]] = p / count
    print(f"028 每轨迹教师正向　QDM {cost['qdm']:,.2f}，同核 MMD {cost['exp']:,.2f}，"
          f"相对差 {cost['qdm'] / cost['exp'] - 1:+.2%}。")


def exact_scores(p, q, rule):
    """Uniform finite supports. Within-source means include independent redraws."""
    a, b, c = [np.clip(overlaps(np.stack(x), np.stack(y)), 0, 1)
               for x, y in ((p, p), (q, q), (p, q))]
    np.fill_diagonal(a, 1.)
    np.fill_diagonal(b, 1.)
    da, db, dc = [np.sqrt(1 - f).mean() for f in (a, b, c)]
    check(da > 1e-12, "单线路禁用归一化分数")
    nearest = c.argmax(axis=0)
    mass = np.bincount(nearest[c.max(axis=0) >= rule["min_fidelity"]], minlength=len(p)) / len(q)
    moments = [(a**k).mean() + (b**k).mean() - 2 * (c**k).mean() for k in (1, 2)]
    return (2 * dc - da - db) / da, mass, moments


def qualifies(score, mass, rule):
    return score <= rule["max_S"] and min(mass) >= rule["min_mode_mass"]


def restricted_cost(positive_grid, passed, consecutive):
    streak = 0
    for cap, ok in zip(positive_grid, passed, strict=True):
        streak = streak + 1 if ok else 0
        if streak == consecutive:
            return cap, True
    return positive_grid[-1], False


def controls(cfg):
    rule = cfg["score"]
    p = [I, X, Y, Z]
    s, mass, moments = exact_scores(p, p[::-1], rule)
    np.testing.assert_allclose([s, *moments], 0, atol=1e-12)
    check(qualifies(s, mass, rule), "分支置换应通过")
    s, mass, _ = exact_scores(p, p[:3], rule)
    np.testing.assert_allclose(s, 1 / 9, atol=1e-12)
    check(s <= rule["max_S"] and not qualifies(s, mass, rule), "漏模式应被拦截")
    print(f"均匀四 Pauli 漏一支　S={s:.6f}，覆盖 {sum(mass >= rule['min_mode_mass'])}/4，联合判据拒绝。")
    rotations = [(I + sign * 1j * Z) / np.sqrt(2) for sign in (-1, 1)]
    s, _, moments = exact_scores([I, Z], rotations, rule)
    np.testing.assert_allclose(moments, [0, .5], atol=1e-12)
    # Within each ensemble both atoms are orthogonal, hence mean distance 1/2.
    np.testing.assert_allclose(s, 2 * np.sqrt(2) - 2, atol=1e-12)
    print(f"同平均信道　D1²={moments[0]:.6f}，D2²={moments[1]:.6f}，S={s:.6f}。")
    grid, k = cfg["teacher_grid"][1:], rule["consecutive"]
    check(k == 2 and len(grid) >= 4, "连续达标规则")
    for start, expected in [([1, 0, 1, 1], (grid[3], True)), ([1, 0], (grid[-1], False))]:
        passed = start + [0] * (len(grid) - len(start))
        check(restricted_cost(grid, passed, k) == expected, "首次连续命中或删失")
    last = [0] * (len(grid) - k) + [1] * k
    check(restricted_cost(grid, last, k) == (grid[-1], True), "末档达标必须与未达标区分")


if __name__ == "__main__":
    config = json.loads((ROOT / "research/protocols/NATIVE-036.json").read_text(encoding="utf-8"))
    budget(config)
    prior_cost()
    controls(config)
    print("设计核验通过。未生成新教师，未运行训练、批量评分或硬件计时。")
