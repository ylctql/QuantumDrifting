"""NATIVE-035 design checks. Exact local probabilities only, no training or shots."""
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
from region_pair import d, teachers
from shared_circuits import features, rng_for


def check_plan(cfg):
    groups = len(cfg["widths"]) * cfg["teachers"] * len(cfg["arms"])
    members = cfg["starts"] * cfg["repeats"] * len(cfg["signs"])
    fits = groups * members
    scores = groups * len(cfg["total"])
    checks = [
        cfg["primary_width"] in cfg["widths"], cfg["signs"] == [0, 1],
        cfg["screen_max"] + 2*cfg["shift_shots_per_sign"] == cfg["replay_max"],
        sorted(set(cfg["total"])) == cfg["total"], cfg["total"][-1] == cfg["cap"],
        fits == cfg["training_runs"], fits * cfg["cap"] == cfg["training_reads"],
        scores == cfg["score_groups"],
    ]
    if not all(checks):
        raise ValueError("Inconsistent design or budget")
    pairs = scores * ((members + 2) * cfg["panel"])**2
    print(f'计划核账  {fits} 条训练  {fits * cfg["cap"]:,} 次读数  '
          f'{scores} 组评分  {pairs:,} 次精确重叠  本次不执行训练或评分', flush=True)


def check_width(cfg, n):
    h = 3*n - 1
    count = 0
    for tid in range(cfg["teachers"]):
        for w in teachers(cfg["teacher_seed"], n, tid):
            np.testing.assert_equal(w.shape, (4, 2*h))
            np.testing.assert_array_equal(w, np.tile(w[:, :h], (1, 2)))
            count += 1
    np.testing.assert_equal(count, 2*cfg["teachers"])

    # Independent synthetic query and reference. Freeze the reference and the
    # query input. The local training convention uses a sum over affected sites.
    rng = rng_for(cfg["algebra_seed"], n)
    f = features(rng.random((1, 3)), 4)[0]
    w = rng.normal(0, .2, (4, h))
    y = rng.normal(0, .3, 2*h)
    x = np.tile(f @ w, 2)
    site = getattr(d.site_success, "py_func", d.site_success)
    region = getattr(d.region, "py_func", d.region)

    def response(a, lo=0, hi=n):
        return sum(site(a, y, n, i) for i in range(lo, hi))

    def shifted(col):
        delta = np.zeros_like(x)
        delta[col] = np.pi/2
        lo, hi = region(n, col)
        return (response(x+delta, lo, hi) - response(x-delta, lo, hi))/2

    # One direction in the four coefficients of every tied RX, RZ and ZZ.
    errors = []
    for j in range(h):
        v = np.zeros_like(w)
        v[:, j] = rng.normal(size=4)
        step = 1e-5
        plus, minus = (np.tile(f @ (w+s*v), 2) for s in (step, -step))
        fd = (response(plus) - response(minus))/(2*step)
        deriv = (f @ v[:, j]) * (shifted(j) + shifted(h+j))
        errors.append(abs(fd-deriv))
    np.testing.assert_allclose(errors, 0., atol=1e-8)
    return (f"n={n}  重复层教师 {count}/{count}  共享参数 {4*h}/{8*h}  "
            f"门位置 {2*h}  逻辑 CX {4*(n-1)}  {h} 列方向导数最大绝对误差 {max(errors):.3g}")


if __name__ == "__main__":
    start = perf_counter()
    spec = json.loads((ROOT / "research/protocols/NATIVE-035.json").read_text(encoding="utf-8"))
    check_plan(spec)
    for index, width in enumerate(spec["widths"], 1):
        result = check_width(spec, width)
        print(f'代数自检 {index}/{len(spec["widths"])}  {perf_counter()-start:.1f}s  {result}', flush=True)
