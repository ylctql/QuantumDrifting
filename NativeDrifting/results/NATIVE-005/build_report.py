"""Rebuild the confirmed NATIVE-005 report and its standalone circuit (ReportLab/Poppler)."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
from xml.sax.saxutils import escape

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
RUN = "652ed7725e9cbc5a"
CONFIRM = ROOT / "runs/NATIVE-005/confirm" / RUN
W, H = A4
M = 40
WIDTH = W - 2*M
INK, MUTED, TEAL, PLUM = "#192D3B", "#465B68", "#086A67", "#744866"
LINE, LIGHT, PAPER = "#CCDADC", "#EDF5F4", "#FFFFFF"
ARMS = ("serial", "single", "direct")
TASKS = ("circle", "noise", "ntangled", "vqe")
NAMES = dict(zip(TASKS, ("单比特大圆", "双比特 XX/ZZ", "三比特 NTangled", "四比特 VQE")))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def text(c, x, y, s, size=10.5, bold=False, color=INK, center=False):
    c.setFillColor(HexColor(color))
    c.setFont("DengBold" if bold else "Deng", size)
    (c.drawCentredString if center else c.drawString)(x, y, str(s))


def rule(c, x, y, x2, y2, color=LINE, width=.7):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(width)
    c.line(x, y, x2, y2)


def rect(c, x, y, w, h, fill, stroke=None, corner=0):
    c.setFillColor(HexColor(fill))
    c.setStrokeColor(HexColor(stroke or fill))
    c.roundRect(x, y, w, h, corner, fill=1, stroke=bool(stroke))


def paragraph(c, top, words, size=11, leading=17, color=MUTED, x=M, width=WIDTH):
    style = ParagraphStyle("body", fontName="Deng", fontSize=size, leading=leading,
                           textColor=HexColor(color), wordWrap="CJK")
    p = Paragraph(escape(words), style)
    _, height = p.wrap(width, H)
    p.drawOn(c, x, H-top-height)
    return top+height


def page(c, number, title, section):
    text(c, M, H-38, "NativeDrifting   /   主要实验结果", 10, True, TEAL)
    text(c, W-M-129, H-38, "NATIVE-005   /   2026.12.10", 9, False, MUTED)
    rule(c, M, H-48, W-M, H-48)
    text(c, M, H-90, title, 25, True)
    rule(c, M, 37, W-M, 37)
    text(c, M, 21, section, 8.5, color=MUTED)
    text(c, W-M-31, 21, f"{number} / 5", 8.5, color=MUTED)


def heading(c, top, s):
    text(c, M, H-top, s, 14, True)


def table(c, top, headers, rows, widths, *, bolds=None, size=10, row_h=26):
    if abs(sum(widths)-WIDTH) > .1:
        raise ValueError("Table width mismatch")
    bolds = bolds or [set() for _ in rows]
    for i, (row, emphasis) in enumerate(zip([headers]+rows, [set()]+bolds)):
        y = H-top-(i+1)*row_h
        if i == 0:
            rect(c, M, y, WIDTH, row_h, LIGHT)
        x = M
        for j, (value, width) in enumerate(zip(row, widths, strict=True)):
            label = str(value)
            bold = i == 0 or j in emphasis
            if pdfmetrics.stringWidth(label, "DengBold" if bold else "Deng", size) > width-6:
                raise ValueError(f"Table text too wide: {label} ({width})")
            text(c, x+5 if j == 0 else x+width/2, y+(row_h-size)/2+1.5, label, size, bold,
                 TEAL if i == 0 else ("#111111" if bold else INK), center=j != 0)
            x += width
        rule(c, M, y, W-M, y)
    return top+(len(rows)+1)*row_h


def best(values, offset, maximize=False):
    winner = (max if maximize else min)(values)
    return {offset+i for i, v in enumerate(values) if v == winner}


def circuit(c):
    """Vector drawing in a 515 x 286 point local coordinate system."""
    w = WIDTH
    rect(c, 0, 0, w, 286, "#F8FBFB", LINE, 5)
    text(c, 15, 263, "直接重叠差的单次读出", 15, True)
    text(c, 15, 242, "固定当前标签 z 的查询态；等概率选源，目标 P 记 s = +1，模型参考 Q 记 s = -1。", 10.5)
    rule(c, 15, 231, w-15, 231)

    def gate(cx, cy, main, index=None, dagger=False, width=47):
        rect(c, cx-width/2, cy-13, width, 26, PAPER, TEAL, 3)
        text(c, cx-(4 if index else 0), cy-4, main, 13, True, TEAL, center=True)
        if index:
            text(c, cx+2, cy-7, index, 7, color=TEAL)
        if dagger:
            text(c, cx+3, cy+3, "†", 8, color=TEAL)

    def meter(cx, cy):
        rect(c, cx-16, cy-13, 32, 26, PAPER, MUTED, 3)
        c.setStrokeColor(HexColor(MUTED))
        c.arc(cx-10, cy-9, cx+10, cy+7, 20, 140)
        rule(c, cx-2, cy-5, cx+6, cy+5, MUTED, 1.2)

    text(c, 15, 209, "筛选寄存器", 10.5, True, TEAL)
    text(c, 15, 190, "同一 Y 的 N 份", 9.5, color=MUTED)
    rule(c, 91, 198, 245, 198, INK, 1.15)
    gate(139, 198, "U", "z", True)
    meter(213, 198)
    text(c, 257, 203, "全部为 0，接受同一事件的一份新副本。", 10.2)
    text(c, 257, 185, "若有非零读数，在同一侧重抽候选。", 9.7, color=MUTED)
    text(c, 15, 163, "N 服从 Poisson(λ)；N = 0 直接接受。", 9.8, color=MUTED)
    rule(c, 15, 150, w-15, 150)
    text(c, 15, 129, "读出寄存器", 10.5, True, TEAL)
    text(c, 15, 109, "接受的 Y", 9.5, color=MUTED)
    rule(c, 91, 117, 342, 117, INK, 1.15)
    gate(121, 117, "U", "z", True)
    gate(186, 117, "D", "j,b", True)
    gate(253, 117, "H", "0,j")
    meter(313, 117)
    text(c, 348, 124, "结果 0 / j / 其余", 10)
    text(c, 348, 106, "m = +1 / -1 / 0", 10, True)
    text(c, 15, 87, "D 的逆门给 |j〉乘 (-i) 的 b 次方；H 仅在 |0〉与 |j〉之间做 Hadamard 变换。", 9.3, color=MUTED)
    rule(c, 15, 76, w-15, 76)
    rect(c, 15, 41, w-30, 26, LIGHT, corner=3)
    text(c, 24, 50, "经典更新", 10.3, True, TEAL)
    text(c, 83, 50, "记录 2sm，按标签及切向轴平均；合并实部、虚部并更新 U。", 10.2)
    text(c, 15, 19, "推理寄存器", 10.2, True, PLUM)
    text(c, 86, 19, "|0…0〉", 10)
    rule(c, 117, 23, 201, 23, INK, 1)
    gate(157, 23, "U", "z")
    text(c, 207, 19, "|ψ〉", 11)
    text(c, 255, 19, "均匀抽 z，以更新后的电路一次制备。", 10)


def quality(c, data):
    page(c, 1, "直接法在四个任务上取得最低平均误差", "四基准确认实验  /  生成质量")
    paragraph(c, 112, "在每臂 20 万份训练目标副本的上限下，直接测量重叠差在大圆、XX/ZZ 噪声及 VQE 上均优于两种碰撞教师，幅度超过预设的 0.01 实用门槛。NTangled 的均值也最低，优势幅度仍待确定。", 12, 19, INK)
    heading(c, 205, "主终点  /  留出态的最优匹配成本")
    paragraph(c, 216, "等权匹配生成态与目标态，取平均 1 - F，再对批次和配对重复求均值。数值越低越好。黑体表示三种训练方法中未舍入均值的行内最优。", 10.5, 16)
    rows, marks = [], []
    for task in TASKS:
        d = data[task]
        vals = [d["budgets"]["200000"]["methods"][a]["ot"] for a in ARMS]
        rows.append([NAMES[task], d["n"], f"{d['initial_ot']:.4f}", *(f"{v:.4f}" for v in vals)])
        marks.append(best(vals, 3))
    table(c, 264, ["目标系综","配对数","训练前","四次串行","随机单碰撞","直接法"], rows,
          [115,58,72,84,96,WIDTH-425], bolds=marks, row_h=29)
    heading(c, 459, "组内配对差  /  同时 95% 置信区间")
    paragraph(c, 471, "每列均为左侧方法减右侧方法。整个区间高于 +0.01 才支持右侧方法具有实用优势；区间完全落入 ±0.01 时判为实用等效。", 10.5, 16)
    rows = []
    for task in TASKS:
        block = data[task]["budgets"]["200000"]["comparisons"]
        pairs = ("serial_minus_single", "serial_minus_direct", "single_minus_direct")
        rows.append([NAMES[task]]+["[%+.4f, %+.4f]" % tuple(block[p]["interval"]) for p in pairs])
    table(c, 520, ["目标系综","串行 - 单碰撞","串行 - 直接","单碰撞 - 直接"], rows,
          [104,137,137,WIDTH-378], size=9.8, row_h=26)
    heading(c, 693, "判断依据")
    paragraph(c, 706, "四个主任务共 1,400 个配对，共享训练源、初值和留出评分随机流。12 项主比较采用 Bonferroni 同时配对 t 区间，家族错误率 5%；预算剩余比例容限为 3%。另有 448 个六态诊断配对，全轮共 1,848 个配对、5,544 次训练。")
    c.showPage()


def method(c, settings):
    page(c, 2, "量子线路与训练参数", "方法  /  锚点筛选、带符号读出与学生更新")
    c.saveState()
    c.translate(M, H-396)
    circuit(c)
    c.restoreState()
    heading(c, 432, "读出量对应哪个方向")
    paragraph(c, 445, "令 X 为查询投影，F 为 X 与候选 Y 的重叠。筛选接受概率为 exp[λ(F-1)]，故被接受的新副本服从核加权锚点混态 τ。两侧的接受率分别归一化。对查询的第 j 个正交基向量，b = 0、1 给出实、虚两个切向轴 v。", 11, 16)
    paragraph(c, 505, "测量的两个非零本征方向是 (x + v)/√2 与 (x - v)/√2。公平选源后，2sm 的期望给出该切向可观测量在 τP 与 τQ 上的期望差。实验将读数均值除以二，组成复切向向量，再以幺正旋转更新学生基。", 11, 16)
    heading(c, 588, "共用的训练与评分设置")
    s = settings
    rows = [
        ["生成器与训练源", f"{s['tickets']} 个等权纯态标签；每个主任务配对抽 {s['train_events']} 个训练事件"],
        ["核与碰撞角", f"λ = {s['bandwidth']}；串行 t = {s['serial_angle']}，单碰撞 t = π/4；直接法每读数 0 次碰撞"],
        ["读出标定", "沿用 π/6 公开校准点；串行、单碰撞、直接的增益分别为 4.18775、4、1"],
        ["优化与分批", f"初始步长 {s['learning_rate']}，随已用预算衰减；每切向轴通常重复 {s['repeats']} 次，临界时 1 次"],
        ["标签更新", "1、2 比特每步更新全部标签；3、4 比特打乱顺序，每步更新 2 个"],
        ["预算与评分", f"5 / 10 / 20 万目标副本；每次评分 {s['score_batches']} 批 × {s['score_events']} 个独立留出样本"],
    ]
    table(c, 603, ["环节","正式设置"], rows, [115, WIDTH-115], size=10, row_h=23)
    paragraph(c, 772, "训练读数为有限副本模拟；留出匹配和物理诊断使用精确态矢。", 9.8, 14)
    c.showPage()


def resources(c, data):
    page(c, 3, "达到预设精度需要多少副本", "资源  /  达标率、截断平均预算与逻辑操作")
    paragraph(c, 110, "在 5、10、20 万份目标副本三个档位检查误差。首次达标记该档名义预算，未达标按 20 万份计入截断均值。每个档位评价最后一次已付清的更新。", 11.5, 18)
    heading(c, 187, "达标次数与比例  /  越高越好")
    rows, marks, costs, cmarks = [], [], [], []
    for task in TASKS:
        d, name = data[task], NAMES[task]
        att = [d["attainment"][a] for a in ARMS]
        ns = [a["hits"] for a in att]
        rows.append([name, f"{att[0]['threshold']:.2f}", *(f"{n}/{d['n']} · {100*n/d['n']:.1f}%" for n in ns)])
        marks.append(best(ns, 2, True))
        nums = [a["restricted_mean_grid_budget"]/1e4 for a in att]
        costs.append([name, *(f"{v:.2f}" for v in nums)])
        cmarks.append(best(nums, 1))
    table(c, 206, ["目标系综","阈值","四次串行","随机单碰撞","直接法"], rows,
          [95,47,124,124,WIDTH-390], bolds=marks, size=10, row_h=27)
    heading(c, 389, "截断平均预算  /  万份训练目标态，越低越好")
    table(c, 408, ["目标系综","四次串行","随机单碰撞","直接法"], costs,
          [123,130,130,WIDTH-383], bolds=cmarks, row_h=26)
    heading(c, 586, "主终点的逻辑操作  /  平均每次训练")
    paragraph(c, 599, "左侧三列为部分 SWAP 数，右侧三列为末端读出逆线路数，按每类资源分别标出最少用量。", 10.5, 15)
    rows, marks = [], []
    for task in TASKS:
        costs = [data[task]["budgets"]["200000"]["methods"][a]["mean_train_cost"] for a in ARMS]
        swaps = [v["partial_swaps"] for v in costs]
        reads = [v["readout_inverses"] for v in costs]
        rows.append([NAMES[task]]+[f"{v:,.0f}" for v in swaps+reads])
        marks.append(best(swaps, 1) | best(reads, 4))
    text(c, M+194, H-631, "部分 SWAP", 10, True, center=True)
    text(c, M+407, H-631, "末端读出逆线路", 10, True, center=True)
    table(c, 638, ["目标系综","串行","单碰撞","直接","串行","单碰撞","直接"], rows,
          [95,70,70,70,70,70,WIDTH-445], bolds=marks, size=9.6, row_h=24)
    bill = data["vqe"]["budgets"]["200000"]["methods"]["direct"]["mean_train_cost"]
    paragraph(c, 767, f"VQE 直接法在主终点平均消耗 {bill['target_copies']:,.0f} 份目标副本、{bill['reference_copies']:,.0f} 份模型参考副本，并调用 {bill['screen_inverses']:,.0f} 次筛选逆线路。以上均为模拟的逻辑操作。", 9.8, 13)
    c.showPage()


def scope(c, data):
    page(c, 4, "目标系综与物理读出", "泛化范围  /  实例划分与物理量诊断")
    heading(c, 131, "四个任务怎样取样")
    descriptions = [
        ("单比特大圆", "均匀抽取 XZ 大圆上的实纯态。每个配对重新抽训练及留出样本，检验生成态偏离平面的程度。"),
        ("双比特 XX/ZZ", "同一输入以 0.8 / 0.2 概率经历 XX / ZZ 生成的旋转，角度在 [-π/3, π/3] 上均匀。独立抽取留出集，检查 |10〉布居。"),
        ("三比特 NTangled", "独立单比特 Haar 乘积态输入深度 3 的 HWE 电路。两组权重对应 0.05、0.25 的目标可集中纠缠量，两源等权，训练隐藏分支。"),
        ("四比特 VQE", "1,500 条电路按输出保真度 ≥0.9999 连边，聚为 67 组。确认集按组隔离，训练 29 组、留出 18 组，留出覆盖五类哈密顿量中的四类。"),
    ]
    y = 151
    for name, desc in descriptions:
        text(c, M, H-y-11, name, 10.7, True, TEAL)
        end = paragraph(c, y, desc, 10.7, 16, x=M+110, width=WIDTH-110)
        rule(c, M, H-end-7, W-M, H-end-7)
        y = end+19
    heading(c, 385, "主终点的物理诊断  /  误差越低越好")
    diag = [
        ("大圆 · Pauli Y 期望平方", "circle", "observable", "obs"),
        ("XX/ZZ · |10〉布居均值绝对差", "noise", "observable", "gap"),
        ("NTangled · 纠缠量分布 W1", "ntangled", "ce_w1", "raw"),
        ("NTangled · 低纠缠占比误差", "ntangled", "low_ce_mass_error", "percent"),
        ("VQE · TFIM 每格点能量 W1", "vqe", "tfim_energy_w1_per_site", "raw"),
        ("VQE · Heisenberg 每格点能量 W1", "vqe", "heisenberg_energy_w1_per_site", "raw"),
    ]
    rows, marks = [], []
    for label, task, key, kind in diag:
        metrics = data[task]["budgets"]["200000"]["methods"]
        vals = [metrics[a][key] for a in ARMS]
        if kind == "gap":
            vals = [abs(v-metrics[a]["target_observable"]) for a, v in zip(ARMS, vals)]
        rows.append([label]+[f"{v*100:.1f} 个百分点" if kind == "percent" else f"{v:.4f}" for v in vals])
        marks.append(best(vals, 1))
    table(c, 404, ["留出读出","四次串行","随机单碰撞","直接法"], rows,
          [198,106,106,WIDTH-410], bolds=marks, size=9.9, row_h=27)
    paragraph(c, 606, "W1 为一阶 Wasserstein 距离。低纠缠指可集中纠缠量 <0.15；布居诊断取跨配对平均布居之差的绝对值。大圆目标的 Pauli Y 期望平方为 0。")
    heading(c, 674, "低误差排序与绝对生成质量")
    paragraph(c, 687, f"NTangled 三臂的低纠缠占比误差均超过 42 个百分点。VQE 直接法的 OT 成本为 {data['vqe']['budgets']['200000']['methods']['direct']['ot']:.4f}，独立真实样本对真实样本为 {data['vqe']['real_to_real_ot']:.4f}；使用训练态矢离线拟合的 12 态诊断为 {data['vqe']['offline_12_state_ot']:.4f}。VQE 区间描述固定留出库上的重采样和训练波动。")
    c.showPage()


def mechanism(c, data):
    page(c, 5, "六态诊断揭示漂移的零场限制", "机制对照  /  冻结场与训练后分布")
    paragraph(c, 110, "目标为六个等权 Pauli 本征态。每态由两个学生标签表示，学生整体绕 Z 轴旋转。两种初始角度各做 224 个配对，沿用对应种子。22.5° 检查弱场读出，45° 检查错误平衡。", 11.5, 18)
    heading(c, 202, "训练后的精确离散 OT 成本  /  越低越好")
    rows, marks = [], []
    for task, label in (("six22","22.5°"),("six45","45°")):
        d = data[task]
        metrics = d["budgets"]["200000"]["methods"]
        vals = [metrics[a]["ot"] for a in ARMS]
        hits = [round(metrics[a]["improved_by_002"]*d["n"]) for a in ARMS]
        rows.append([label,f"{d['initial_ot']:.4f}",*(f"{v:.4f}" for v in vals)," / ".join(map(str, hits))])
        marks.append(best(vals, 2))
    table(c, 223, ["起始角","训练前","四次串行","随机单碰撞","直接法","改善次数（串 / 单 / 直）"], rows,
          [54,64,75,80,66,WIDTH-339], bolds=marks, size=9.7)
    paragraph(c, 316, "每臂最终平均误差均高于同角度的训练前基准。改善次数指单个配对中 OT 较初值至少下降 0.02。黑体只比较三个训练臂。")
    heading(c, 389, "固定查询点的读出精度  /  分量估计 RMSE")
    rows, marks = [], []
    for task, label in (("six22","22.5°"),("six45","45°")):
        d = data[task]
        vals = [d["frozen_readout"][a]["rmse_to_direct_oracle"] for a in ARMS]
        truth = d["frozen_oracle_component"]
        rows.append([label, "0" if abs(truth) < 1e-12 else f"{truth:.4f}", *(f"{v:.4f}" for v in vals)])
        marks.append(best(vals, 2))
    table(c, 409, ["起始角","理论分量","四次串行","随机单碰撞","直接法"], rows,
          [76,104,108,116,WIDTH-404], bolds=marks)
    paragraph(c, 501, "各臂在相同冻结点单独测 8,192 次。22.5° 时直接法的弱场读数更精确。45° 时三个期望切向分量均为零，三种估计的同时区间均含零；提高读出精度仍无法产生期望推力。")
    heading(c, 605, "实验记录与数据来源")
    entries = [("正式汇总", f"runs/NATIVE-005/confirm/{RUN}/comparison.json"),
               ("预登记", "research/cards/NATIVE-005.md  ·  research/protocols/NATIVE-005.json"),
               ("运行核验", "python -B -X utf8 research/four_benchmarks.py verify")]
    y = 630
    for name, value in entries:
        text(c, M, H-y, name, 10.2, True, TEAL)
        text(c, M+60, H-y, value, 9.7)
        y += 22
    text(c, M, H-710, "原始来源", 10.2, True, TEAL)
    links = [("QuDDPM 论文", "https://arxiv.org/abs/2310.05866"),
             ("NTangled 权重", "https://github.com/LSchatzki/NTangled_Datasets/tree/f3a68ffeb459e8775dec016bcae2cdcfa1d370e4"),
             ("VQE 电路库", "https://github.com/Qulacs-Osaka/VQE-generated-dataset/tree/e068fc4140553ee2ab7e0c11c2e7c60867ebb75a")]
    for i, (name,url) in enumerate(links):
        x = M+60+i*112
        text(c, x, H-710, name, 10.2, color=TEAL)
        width = pdfmetrics.stringWidth(name, "Deng", 10.2)
        rule(c, x, H-713, x+width, H-713, TEAL, .5)
        c.linkURL(url, (x,H-715,x+width,H-697), relative=0)
    paragraph(c, 742, "报告采用正式确认收据。开发阶段另有 72 个配对、216 次训练，用于样本量规划。", 10, 15)
    c.showPage()


def main():
    fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    for name, fname in (("Deng","Deng.ttf"),("DengBold","Dengb.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(fonts/fname)))
    data = read(CONFIRM/"comparison.json")
    spec = read(ROOT/"research/protocols/NATIVE-005.json")
    manifest = read(CONFIRM/"manifest.json")
    if {key:data[key]["n"] for key in data} != manifest["counts"]:
        raise ValueError("Report and registered sample sizes differ")
    # Publish only after all pages and standalone renditions were produced.
    with tempfile.TemporaryDirectory(dir=OUT) as temporary:
        temp = Path(temporary)
        chart = Canvas(str(temp/"direct-readout.pdf"), pagesize=(WIDTH,286))
        chart.setTitle("直接重叠差的量子线路")
        circuit(chart)
        chart.showPage()
        chart.save()
        subprocess.run(["pdftoppm","-singlefile","-r","220","-png",str(temp/"direct-readout.pdf"),
                        str(temp/"direct-readout")], check=True)
        c = Canvas(str(temp/"four-benchmarks.pdf"), pagesize=A4, pageCompression=1)
        c.setTitle("量子原生漂移模型 · 四基准三方对照")
        c.setAuthor("NativeDrifting")
        quality(c,data)
        method(c,spec["settings"])
        resources(c,data)
        scope(c,data)
        mechanism(c,data)
        c.save()
        for name in ("direct-readout.pdf","direct-readout.png","four-benchmarks.pdf"):
            (temp/name).replace(OUT/name)
    print(OUT/"four-benchmarks.pdf")


if __name__ == "__main__":
    main()
