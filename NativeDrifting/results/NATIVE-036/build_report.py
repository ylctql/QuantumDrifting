"""Rebuild the NATIVE-036 development report after ensemble_distillation.py verify."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys

from pypdf import PdfReader
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / "research"))
from curve_progress import Progress

RUN = ROOT / "runs/NATIVE-036/3d56992f3fa6e63d"
NAMES = {"qdm": "QDM", "exp": "同核 MMD", "ot": "全局 OT", "dot": "修正 OT"}
W, H = 860, 610
INK, BODY, GREY = "#122F45", "#274559", "#466578"
TEAL, RUST, PALE, MINT, LIGHT = "#00695D", "#A3401B", "#EFF4F7", "#E2F4ED", "#D1E0E5"
for face, file in [("normal", "msyh.ttc"), ("bold", "msyhbd.ttc")]:
    pdfmetrics.registerFont(TTFont(face, "C:/Windows/Fonts/" + file))


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def collect():
    man = read(RUN / "manifest.json")
    raw = json.dumps(man, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    assert sha256(raw).hexdigest() == "3d56992f3fa6e63dd1621f37c6a9fbb62f0e40bdf9a1a45a9172889ad2eceaa0"
    for name, digest in man["files"].items():
        assert sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    p = read(ROOT / "research/protocols/NATIVE-036.json")
    summary, lock = read(RUN / "summary.json"), read(RUN / "lock.json")
    assert all(summary[k] == v for k, v in lock.items())
    assert summary["split"] == "development" and summary["verdict"] == "stopped_at_tuning"
    assert summary["zero_hits"] == ["qdm", "exp"] and not (RUN / "eval").exists()
    assert p["methods"] == list(NAMES) and lock["choices"] == dict(qdm=3, exp=0, ot=3, dot=0)
    with (RUN / "curves.csv").open(encoding="utf-8-sig", newline="") as f:
        all_rows = list(csv.DictReader(f))
    book, caps = summary["ledger"], p["teacher_grid"]
    assert len(all_rows) == book["scored_snapshots"] == 704
    assert all(r["stage"] == "tune" and r["replica"] == "0" for r in all_rows)
    rows = [r for r in all_rows if r["axis"] == "teacher"]
    idx = {(r["method"], int(r["choice"]), int(r["instance"]), int(r["cap"])): r for r in rows}
    assert len(idx) == len(rows) == 64 * len(caps)
    end = [r for r in rows if int(r["cap"]) == caps[-1]]
    assert len(end) == book["paths"] == 64 and all(int(r["teacher"]) == caps[-1] for r in end)
    for k in ["teacher", "student", "bell", "inverse", "teacher_cx", "student_cx", "bell_cx"]:
        assert sum(int(r[k]) for r in end) == book[k]
    for r in rows:
        hits = [int(r[f"mode_{i}"]) for i in range(4)]
        assert sum(hits) + int(r["uncovered"]) == 1024
        assert sum(n >= 64 for n in hits) == int(r["modes"])
        assert (float(r["S"]) <= .30) == (r["S_pass"] == "True")
        assert (r["modes"] == "4") == (r["covered"] == "True")
        assert (r["S_pass"] == r["covered"] == "True") == (r["hit"] == "True")
    pos = [r for r in rows if int(r["cap"])]
    assert [sum(r[k] == "True" for r in pos) for k in ("S_pass", "covered", "hit")] == [25, 2, 1]
    chosen, score, cost, curves = {}, [], [], []
    for m, name in NAMES.items():
        for c, rec in enumerate(lock["tuning"][m]):
            paths = [[idx[m, c, i, cap] for cap in caps[1:]] for i in range(4)]
            finals = [path[-1] for path in paths]
            for flag, key in [("S_pass", "S_only"), ("covered", "modes_only"), ("hit", "A")]:
                def passed(path):
                    return any(a[flag] == b[flag] == "True" for a, b in zip(path, path[1:]))
                assert sum(map(passed, paths)) == rec[key]
            assert rec["A"] == 0 and rec["L"] == caps[-1]
            assert abs(mean(float(r["S"]) for r in finals) - rec["S_f"]) < 1e-12
        c = lock["choices"][m]
        chosen[m] = group = [[idx[m, c, i, cap] for i in range(4)] for cap in caps]
        rec = lock["tuning"][m][c]
        last = group[-1]
        score.append([name, rec["S_f"], mean(int(r["modes"]) for r in last),
                      rec["S_only"], rec["modes_only"], rec["A"]])
        cost.append([name, *[mean(int(r[k]) for r in last) for k in
                             ("teacher_opened", "teacher_used", "teacher_replay", "student", "bell", "updates")]])
        curves.append([name, *[mean(float(r["S"]) for r in g) for g in group]])
    assert chosen["ot"][-1][1]["hit"] == "True" and chosen["ot"][-2][1]["covered"] == "True"
    assert [r["modes"] for r in chosen["dot"][-1]] == ["2", "2", "2", "3"]
    with (OUT / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["方法", "入选日程编号", "调参教师数", "每条教师调用", "末档平均误差S", "末档平均覆盖分支数",
                    "连续两档误差合格教师数", "连续两档覆盖合格教师数", "连续两档联合合格教师数",
                    "平均新开事件", "平均使用事件", "平均重放", "平均学生正向", "平均训练读数", "平均更新数"])
        for m, row, res in zip(NAMES, score, cost):
            w.writerow([row[0], lock["choices"][m], 4, caps[-1], *row[1:], *res[1:]])
    return chosen, score, cost, curves, caps, book


def label(c, x, y, s, size=12, color=BODY, bold=False, center=False, width=None):
    face = "bold" if bold else "normal"
    length = pdfmetrics.stringWidth(s, face, size)
    assert length <= (width or (W - x - 25)), (s, length)
    c.setFillColor(HexColor(color))
    c.setFont(face, size)
    (c.drawCentredString if center else c.drawString)(x, H-y, s)


def box(c, x, y, w, h, color):
    c.setFillColor(HexColor(color))
    c.rect(x, H-y-h, w, h, stroke=0, fill=1)


def line(c, x1, y1, x2, y2, color=LIGHT, weight=1):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(weight)
    c.line(x1, H-y1, x2, H-y2)


def header(c, n, tag, title, sub):
    label(c, 36, 32, "NATIVE-036    /    三比特随机线路系综蒸馏    /    " + tag, 11, TEAL, True)
    label(c, 757, 32, f"{n:02d}   /   03", 11, GREY, True)
    label(c, 36, 72, title, 24, INK, True)
    label(c, 36, 100, sub, 12)
    line(c, 36, 567, 824, 567)
    label(c, 36, 588, "开发调参   /   有限副本模拟   /   runs/NATIVE-036/3d56992f3fa6e63d/summary.json", 10, GREY)
    label(c, 725, 588, "2026-12-14", 10, GREY)


def table(c, y, heads, rows, widths, fmts, dirs, h=31, size=12):
    assert sum(widths) == 788
    box(c, 36, y, 788, h, INK)
    for i, row in enumerate([heads] + rows):
        x, top = 36, y+i*h
        if i:
            box(c, 36, top, 788, h, PALE if i % 2 else "#FFFFFF")
        for j, (v, w) in enumerate(zip(row, widths, strict=True)):
            best = bool(i and dirs[j] and v == dirs[j](r[j] for r in rows))
            if best:
                box(c, x, top, w, h, MINT)
            s = fmts[j].format(v) if i else v
            label(c, x+w/2, top+h/2+4, s, size if i else size-1,
                  "#FFFFFF" if not i else TEAL if best else BODY, best or not i, True, w-3)
            x += w
    line(c, 36, y+len([heads]+rows)*h, 824, y+len([heads]+rows)*h)


def overview(c, data):
    chosen, score, _, curves, _, _ = data
    header(c, 1, "结果", "64 次训练，没有一次连续两档过关",
           "每个教师随机给出四种线路。学生要把四种都学到，同时让整体误差 S 不超过 0.30。两项要在同一教师上连续两档达标。")
    label(c, 36, 135, "各方法选好学习率后，在同一组 4 位调参教师上的表现", 14, INK, True)
    table(c, 149, ["方法", "末档平均 S ↓", "末档平均覆盖 ↑", "误差连续合格", "覆盖连续合格", "两项连续合格"],
          score, [116, 128, 143, 132, 133, 136], ["{}", "{:.4f}", "{:.2f} / 4", "{}/4", "{}/4", "{}/4"],
          [None, min, max, max, max, max], 32)
    label(c, 36, 330, "前两个指标是末档均值，后三列是训练中曾连续两档过关的教师数。绿色粗体标出各列最优值，最后一列全部并列为零。", 11, GREY)
    label(c, 36, 351, "每档独立生成 1,024 个样本，每种线路至少分到 64 个才算覆盖。末档用完 262,144 次教师调用。", 11, GREY)
    label(c, 36, 387, "为什么平均误差低，仍然没通过？", 15, INK, True)
    prev, last = (float(g[1]["S"]) for g in chosen["ot"][-2:])
    for y, name, txt in [
        (416, "修正 OT", "末档平均误差最低，但四位教师分别只覆盖 2、2、2、3 种线路。每位教师至少漏了一种。"),
        (444, "全局 OT", f"在第 2 位教师上，最后两档都覆盖四种线路。误差从 {prev:.4f} 降到 {last:.4f}，只在末档过线。"),
        (472, "QDM", f"平均误差从 {curves[0][1]:.4f} 降到 {curves[0][-1]:.4f}，末档平均只覆盖一种线路。没有证据表明它能省教师调用。")]:
        label(c, 36, y, name, 12, TEAL, True)
        label(c, 125, y, txt, 12)
    box(c, 36, 496, 788, 54, "#FAEFE8")
    label(c, 49, 517, "达到预设停止条件", 12, RUST, True)
    label(c, 49, 537, "QDM 和同核 MMD 均为 0/4，未启动另 16 位教师的 128 次评估。结果只反映调参阶段，无法比较达标成本。", 11.5, BODY)
    c.showPage()


def budget(c, data):
    _, _, cost, curves, caps, book = data
    header(c, 2, "训练过程与资源", "用完相同的教师调用次数，四种方法的总开销不同",
           "4 种方法各试 4 组学习率，每组训练 4 位教师，各 1 个初值。共享初值、查询输入和门更新顺序。下表只列每种方法入选的一组。")
    label(c, 36, 132, "按累计教师正向调用次数看平均误差 S，越低越好", 14, INK, True)
    table(c, 145, ["方法", "初始化"]+[f"{x:,}" for x in caps[1:]], curves, [100]+[86]*8,
          ["{}"]+["{:.4f}"]*8, [None, None]+[min]*7, 26, 11)
    label(c, 36, 296, "64 次训练共检查 448 次，25 次误差合格，2 次覆盖合格，仅 1 次同时合格。同一次训练的不同档位不能当作独立实验。", 11, GREY)
    label(c, 36, 326, "末档每次训练平均用量，包含已消耗但未完成更新的部分", 14, INK, True)
    table(c, 339, ["方法", "新开教师事件", "已用教师事件", "教师重放", "学生正向", "总读数", "更新次数"], cost,
          [109, 115, 115, 117, 116, 122, 94], ["{}"]+["{:,.2f}"]*6, [None]*7, 26, 11)
    label(c, 36, 489, "已用教师事件数加重放次数等于教师正向调用数。每条训练最多调用教师 262,144 次或读出 1,048,576 次，本次均先用完教师额度。", 10.8)
    label(c, 36, 509, f"64 次训练合计调用教师 {book['teacher']:,} 次、学生正向 {book['student']:,} 次，共 {book['bell']:,} 次 Bell 读出，查询逆线路执行同样多次。", 10.8)
    label(c, 36, 529, f"评分另计，共 {book['scored_snapshots']} 个快照、{book['student_score_draws']:,} 个样本。每条含初始档、7 个教师档和 3 个总读数档。仅用教师档判定连续达标。", 10.8)
    label(c, 36, 549, "未通过时按上限计分，实际达标时间未知。没有独立评估数据，不能估计预定的教师配对区间或推断谁更省。", 10.8, RUST, True)
    c.showPage()


def circuit(c):
    header(c, 3, "测量与生成线路", "训练每次测量只返回一位，生成时运行两层学生线路",
           "教师等概率随机选取四条八层 Ising 线路之一，隐藏分支身份、角度和逆线路。同一事件最多正向使用 128 次，包含首次调用。")
    label(c, 36, 133, "训练  /  同时制备三对 Bell 态，图中两条线各代表三个比特", 14, INK, True)
    for y, s in [(173, "系统  000"), (222, "辅助  000")]:
        label(c, 38, y+4, s, 11)
        line(c, 111, y, 652, y, GREY, 1.4)
    for x in [197, 505]:
        line(c, x, 173, x, 222, INK, 1.5)
        c.setFillColor(HexColor(INK))
        c.circle(x, H-173, 4.5, fill=1, stroke=0)
        c.circle(x, H-222, 9, fill=0, stroke=1)
        line(c, x, 213, x, 231, INK, 1.5)
    for x, y, w, s in [(127,173,40,"H"), (234,173,104,"参考 U"), (356,173,112,"查询 V 的逆"),
                        (540,173,40,"H"), (600,173,52,"测 Z"), (600,222,52,"测 Z")]:
        box(c, x, y-14, w, 28, MINT)
        label(c, x+w/2, y+4, s, 11, TEAL, True, True, w)
    box(c, 671, 153, 153, 89, PALE)
    for y, s in [(176,"六位测量结果"), (199,"全为 0 记成功"), (222,"其余均记失败")]:
        label(c, 747, y, s, 11, INK, True, True, 150)
    label(c, 36, 264, "H 和受控非门分别作用于各对。参考 U 来自教师或冻结的学生，V 为本次查询。每次移位只变一个门角，正负 π/2 各读 4 次。", 11)
    label(c, 36, 292, "怎样用读数更新学生", 14, INK, True)
    for y, key, s in [
        (317, "QDM / MMD", "每个查询每侧 4 个位置，筛选次数服从均值 2 的泊松分布。超过 120 次或有一次失败即拒绝。"),
        (338, "", "QDM 拒绝后重抽，MMD 拒绝记零。通过后取正负移位成功率之差，按 4 个位置平均，教师侧减学生侧。"),
        (363, "两种 OT", "每侧用 8 个查询和 8 份参考做一一匹配，每格读 4 次。配对后取移位成功率差的一半。"),
        (384, "", "全局 OT 只用教师侧，修正 OT 再减去学生自匹配项。各法均按 8 个查询平均，用 Adam 更新一列权重。"),
        (409, "学习率", "0.03 和 0.15 各试固定或总读数超过 65,536 后降为四分之一。QDM 与全局 OT 选 0.15 衰减，另两法选 0.03 固定。")]:
        label(c, 36, y, key, 11, TEAL, True)
        label(c, 130, y, s, 10.9)
    label(c, 36, 443, "部署  /  每次独立抽取一组输入，生成一条三比特线路", 14, INK, True)
    for x, w, s in [(36, 165, "三维随机输入"), (222, 164, "4 个特征 × 16 列权重"),
                     (407, 196, "RX、RZ、相邻 RZZ   × 2 层"), (624, 200, "输出一次  /  共 8 个 CX")]:
        box(c, x, 459, w, 37, MINT)
        label(c, x+w/2, 482, s, 11, TEAL, True, True, w)
        if x > 36:
            label(c, x-11, 483, "→", 12, GREY, True, True, 20)
    label(c, 36, 522, "共享学生用常数和三个余弦特征产生 16 个门角。八层教师含 32 个 CX，四法学生都固定为两层，无法比较各法的最低所需深度。", 11)
    label(c, 36, 544, "这里只模拟有限次数的二值读出。评分单独使用矩阵真值，每档两组各 512 个样本。最大过程保真度低于 0.5 的样本不归类。", 11, GREY)
    c.showPage()


def main():
    with Progress("NATIVE-036 report", 6) as bar:
        data = collect()
        bar.advance()
        for file in ["results", "circuit"]:
            c = Canvas(str(OUT / (file+".pdf")), pagesize=(W, H), invariant=1)
            c.setTitle("NATIVE-036 · 四分支量子线路蒸馏" if file == "results" else "NATIVE-036 · 训练与生成线路")
            if file == "results":
                overview(c, data)
                budget(c, data)
            circuit(c)
            c.save()
        bar.advance()
        for i, name in enumerate(["overview", "resources", "circuit"], 1):
            subprocess.run(["pdftoppm", "-png", "-singlefile", "-scale-to", "1400", "-f", str(i), "-l", str(i),
                            "results.pdf", name], cwd=OUT, check=True)
            bar.advance()
        pages = [p.extract_text() for p in PdfReader(OUT / "results.pdf").pages]
        assert len(pages) == 3 and PdfReader(OUT / "circuit.pdf").pages[0].extract_text() == pages[2]
        for row in data[1]:
            assert f"{row[1]:.4f}" in pages[0] and f"{row[2]:.2f} / 4" in pages[0]
        assert all(f"{data[-1][k]:,}" in pages[1] for k in ("bell", "teacher", "student", "student_score_draws"))
        assert "六位测量结果" in pages[2] and "达标成本" in pages[0]
        bar.advance()


if __name__ == "__main__":
    main()
