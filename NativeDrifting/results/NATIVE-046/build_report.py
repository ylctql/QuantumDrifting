"""Rebuild after verifying 044-046 with research/run.py. ReportLab + pypdf + Poppler."""
from pathlib import Path
import json
import subprocess
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from pypdf import PdfReader

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def record(number, digest, cell, passed):
    folder = ROOT / "runs" / ("NATIVE-"+number) / digest
    summary = read(folder/"summary.json")
    receipt = read(folder/("cell-"+cell+".json"))["body"]
    assert summary["signature"] == receipt["signature"]
    assert summary["signature"].startswith(digest) and summary["split"] == "dev"
    assert summary["cells"] == {cell: passed} and receipt["passed"] == passed
    return receipt["observation"]


old = record("044", "afee4acc52ea9d46", "axes", True)
failed = record("045", "aef0551b912bf5d4", "trine", False)
data = record("046", "68ecd6306feb36b7", "trine", True)
assert failed["metrics"]["max_error"] > 1e-9 and data["metrics"]["max_error"] < 1.e-9
direct, seven, exact = (data["rows"][k] for k in ("direct", "seven", "fourteen"))
g0, g7, g14 = direct["full"]["gain"], seven["count"]["gain"], exact["count"]["gain"]
bound = data["ceiling"]
assert g0 < bound < g7 < g14
for name, file in [("C", "msyh.ttc"), ("B", "msyhbd.ttc")]:
    pdfmetrics.registerFont(TTFont(name, "C:/Windows/Fonts/"+file, subfontIndex=0))

ink, dark, grey, rule = "#122C3D", "#254553", "#506979", "#CFDDDF"
teal, orange, light, pale = "#006D66", "#B34D26", "#E5F5F1", "#F2F6F8"
width, height = 660, 864
L, R = 38, 622


def txt(x, y, s, size=11, color=ink, bold=False, align="l"):
    face = "B" if bold else "C"
    span = pdfmetrics.stringWidth(s, face, size)
    x -= span * {"l": 0., "c": .5, "r": 1.}[align]
    if x < -1 or x+span > width+1:
        raise ValueError(s)
    c.setFillColor(HexColor(color))
    c.setFont(face, size)
    c.drawString(x, H-y, s)


def line(x, y, a, b, color=rule, weight=1):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(weight)
    c.line(x, H-y, a, H-b)


def box(x, y, w, h, color):
    c.setFillColor(HexColor(color))
    c.rect(x, H-y-h, w, h, stroke=0, fill=1)


def head(page, title, intro):
    box(L, 31, 16, 5, teal)
    txt(L+23, 38, "NATIVE DRIFTING     /     046", 10, teal, True)
    txt(R, 38, "2026.12.15     /     理论与精确矩阵", 10, grey, False, "r")
    line(L, 52, R, 52)
    txt(L, 96, title, 24, ink, True)
    txt(L, 122, intro, 11.5, dark)
    line(L, 813, R, 813)
    txt(L, 834, "QuantumDrifting      /      68ecd6306feb36b7      /      开发复验", 9, grey)
    txt(R, 834, f"{page:02d}   /   03", 10, teal, True, "r")


def section(y, title):
    txt(L, y, title, 14, teal, True)


def table(top, labels, cols, rows, winners, step=32):
    box(L, top, R-L, step, ink)
    for i, (x, s) in enumerate(zip(cols, labels)):
        txt(x, top+step/2+4, s, 10, "#FFFFFF", True, "r" if i else "l")
    for j, row in enumerate(rows):
        y = top + (j+1)*step
        if j%2 == 0:
            box(L, y, R-L, step, pale)
        for i, (x, s) in enumerate(zip(cols, row)):
            best = (j, i) in winners
            txt(x, y+step/2+4, s, 10.5, teal if best else ink, best, "r" if i else "l")
    line(L, top+(len(rows)+1)*step, R, top+(len(rows)+1)*step)


def diagram(offset):
    # Shared vector drawing for the archive page and the standalone circuit.
    y = offset
    txt(330, y+23, "A1, A2, A3   教师同事件三份      /      B1, B2, B3   学生同一移位分支三份", 11, dark, True, "c")
    start = y+91
    ends = [start+30*i for i in range(6)]
    for i, y0 in enumerate(ends):
        txt(40, y0+4, ("A" if i < 3 else "B")+str(i%3+1), 10, ink, True)
        line(69, y0, 605, y0, "#AABDC6", 1.1)

    def link(x, a, b, color):
        line(x, ends[a], x, ends[b], color, 1.5)
        for i in (a, b):
            yp = ends[i]
            box(x-5, yp-5, 10, 10, "#FFFFFF")
            line(x-4, yp-4, x+4, yp+4, color, 1.85)
            line(x-4, yp+4, x+4, yp-4, color, 1.85)

    for idx in range(2):
        left = 84+idx*210
        txt(left+83, y+53, f"第 {idx+1} 轮   /   7 个部分交换", 10.5, teal, True, "c")
        line(left-7, y+66, left+175, y+66, teal, 1.3)
        for j, (a, b, angle) in enumerate(exact["pulses"][7*idx:7*(idx+1)]):
            link(left+28*j, a, b, teal if j < 3 else orange)
        for i, label in enumerate(["x/4", "x/4", "x/4", "a", "b", "a", "b"]):
            txt(left+28*i, y+265, label, 9, teal if i < 3 else orange, True, "c")
    line(495, y+67, 495, y+254, rule)
    txt(555, y+53, "跨组 Bell", 10.5, ink, True, "c")
    for j in range(3):
        x = 526+30*j
        line(x, ends[j], x, ends[j+3], ink, 1.3)
        for i in (j, j+3):
            box(x-8, ends[i]-8, 16, 16, ink)
            txt(x, ends[i]+3.5, str(j+1), 9, "#FFFFFF", True, "c")
    txt(555, y+265, "同号一对", 9, grey, False, "c")
    line(L, y+282, R, y+282)
    txt(L, y+304, "每轮交换角（弧度）", 10, grey, True)
    for x, title in [(293, "x/4"), (422, "a"), (551, "b")]:
        txt(x, y+304, title, 10, grey, True, "c")
    for j, (title, seq) in enumerate([("七门方案", seven["pulses"]),
                                      ("十四门方案 · 第一轮", exact["pulses"][:7]),
                                      ("十四门方案 · 第二轮", exact["pulses"][7:])]):
        pos = y+328+j*23
        txt(L, pos, title, 10.5)
        for x, i in [(293, 0), (422, 3), (551, 4)]:
            txt(x, pos, f"{seq[i][2]:.8f}", 10, dark, False, "c")
    box(L, y+393, R-L, 61, light)
    txt(L+12, y+416, "相同编号做一次 Bell 测量，数出单态个数 k。十四门线路读出总自旋 J = 3 - k。", 11, teal, True)
    txt(L+12, y+439, "按 k 和移相正负查表，写回角度。部署仅随机选取三支之一，运行一次学生盒。", 10.5, ink)


def doc(name, h):
    global c, H
    H = h
    c = Canvas(str(OUT/name), pagesize=(width, h), invariant=1)
    c.setTitle("相干碰撞与三分支生成误差  |  NATIVE-046")
    c.setAuthor("NativeDrifting")

doc("circuit.pdf", 674)
txt(L, 35, "六比特相干交换   /   七门方案只做一轮，使用单独的角度", 15, ink, True)
diagram(46)
def angle_labels(method):
    from math import atan, degrees, sqrt
    rows = method["count_given_j"]
    angles = []
    for k in range(4):
        p, n = [sum(law[j]*rows[j][k] for j in range(4)) for law in data["sectors"]]
        angles.append(f"{degrees(atan((p-n)/(p+n)/sqrt(3))):+.5f}°")
    return angles


txt(L, 528, "探针移相为 +30° 时的回写角。若取 -30° 则整行反号。", 11, ink, True)
table(545, ["单态数 k", "0", "1", "2", "3"], [48, 250, 368, 489, 609],
      [["七门", *angle_labels(seven)], ["十四门", *angle_labels(exact)]], set(), 26)
txt(L, 648, "每个叉号对表示 exp(-i × 交换角 × SWAP)。仅用于共享未知旋转、目标相位等概率 ±30° 的正三角任务。", 10, grey)
c.showPage()
c.save()

doc("results.pdf", height)
head(1, "相干碰撞改变了更新步长", "三分支任务中，方向判断的成功率完全相同。保留置信度能减少写回后的配对误差。")
section(164, "01    一次训练决策的收益")
txt(L, 190, "教师和学生都是大圆上的等权正三角，共享未知坐标系。教师相对学生转动 +30° 或 -30°，等概率。")
txt(L, 210, "每次仅给同一教师事件三份和同一移位学生三份。提交一个共享角度后，按三支最优配对评分。")
initial = g14+exact["count"]["loss"]
methods = [("原始交换符号乘积", direct["parity"]["gain"]),
           ("标准跨组 Bell，全部记录", g0), ("先测一对 Bell 的理论上界", bound),
           ("七门，单态计数", g7), ("十四门，单态计数", g14)]
rows = []
for idx, (name, val) in enumerate(methods):
    rows.append([name, ("≤ " if idx == 2 else "")+f"{val*1e6:.4f}",
                 ("≥ " if idx == 2 else "")+f"{initial-val:.8f}"])
best = max(range(len(methods)), key=lambda i: methods[i][1])
table(233, ["策略", "期望下降量（百万分之一）", "最终配对误差"], [L+10, 452, R-12],
      rows, {(best, j) for j in range(3)}, 32)
txt(L, 448, f"初始误差 {initial:.8f}。理论上界允许任意旋转首对 Bell 基，并对余下四比特做任意联合测量。", 10, grey)
box(L, 472, R-L, 93, light)
txt(L+14, 502, f"{g14/g0-1:+.2%}", 19, teal, True)
txt(L+194, 502, f"{g14-g0:.8f}", 19, teal, True)
txt(L+403, 502, f"{exact['full']['sign_accuracy']:.4%}", 19, teal, True)
for dx, label in [(14, "相对标准完整 Bell"), (194, "比标准完整 Bell 少的误差"), (403, "各方案的最优判向率")]:
    txt(L+dx, 530, label, 10.2, ink, True)
txt(L+14, 550, "十四门的下降量增幅", 9.5, grey)
txt(L+194, 550, "最终误差相对仅降低约 0.0295%", 9.5, grey)
txt(L+403, 550, "由理想概率精确计算", 9.5, grey)
section(610, "02    两种不同的理论结论")
txt(L, 638, "每个角度的正三角都具有相同的一阶、二阶矩。二阶 MMD 恒为零，最多两份同事件教师态无法判向。")
txt(L, 660, "三份可以提取三倍角信号。平均更新仍正比于三阶 MMD 的负梯度。若直接评分三阶 MMD，")
txt(L, 682, "最优符号更新已经足够，完整 Bell 和两种碰撞均取得 1/512 的期望下降。")
txt(L, 730, "双轴对照    /    NATIVE-044", 11, orange, True)
txt(L, 754, "双轴中仅按已知夹角排斥就能使误差降低 0.1875。旧三门碰撞输给保留全部记录的跨组 Bell。")
txt(L, 776, f"按总自旋分块再选择角度，较完整 Bell 仅再降低 {old['metrics']['over_full_bell']:.8f}，仍属二阶矩任务。")
c.showPage()

head(2, "用部分交换读出总自旋", "青色表示师生间碰撞，橙色表示教师组三比特的相位操作。交叉处只有带叉号的端点相互作用。")
diagram(143)
section(636, "03    十四门的回写规则")
txt(L, 663, "令探针移相为 ±30°。正移相用下表，负移相将 m 反号。回写角度为 arctan(m × tan 30°)。")
table(685, ["单态数 k", "0", "1", "2", "3"], [48, 302, 400, 500, 610],
      [["总自旋 J", "3", "2", "1", "0"], ["后验符号均值 m", "1/294", "-1/34", "1/14", "-1/10"]], set(), 29)
txt(L, 794, "七门的计数有少量混淆，按自身转移概率重新计算 m。两种方案都不舍弃任何结果。", 10, grey)
c.showPage()

head(3, "额外交换的成本与噪声", "结果来自小矩阵精确枚举。噪声率是模拟中的替换概率，不对应实际器件的平均门不保真度。")
section(168, "04    每次碰撞后局部退极化")
txt(L, 193, "以概率 r 将刚作用的两个比特换成完全混合态并断开与其余比特的关联。按已知噪声重算最优步长。")
txt(L, 214, "末测理想。下表报告期望配对误差的下降量，单位为百万分之一。每行最佳值加粗。")
rows, leaders = [], set()
for j, (row7, row14) in enumerate(zip(seven["local_noise"], exact["local_noise"])):
    vals = [g0, row7["count_gain"], row14["count_gain"]]
    rows.append([f"{row7['rate']:.3f}"]+[f"{x*1e6:.3f}" for x in vals])
    leaders.update((j, i+1) for i, v in enumerate(vals) if v == max(vals))
table(237, ["替换概率 r", "完整 Bell", "七门计数", "十四门计数"], [L+12, 317, 464, R-14], rows, leaders, 30)
txt(L, 470, "r = 0.001 时，两方案均低于理想先测类的理论上界，仍胜过固定标准 Bell。r = 0.01 时仅七门领先。")
section(512, "05    训练和部署分别计费")
txt(L, 537, "每次决策用一个教师事件，正向 3 次，含额外重放 2 次。学生正向 3 次。无逆、无重试、无后选择。")
txt(L, 558, "末测均为 3 CX、3 H、6 位读出。两种碰撞比标准 Bell 额外增加 7 或 14 次部分交换，需要六比特。")
txt(L, 579, "按理想单次收益除以费用比较，七门总费用须低于完整 Bell 的 1.1441 倍，十四门须低于 1.1564 倍。")
txt(L, 600, "部署一次随机选支和一次学生制备。尚未验证累计训练节省、独立任务泛化或实机表现。")
section(649, "06    核验范围与来源")
txt(L, 675, "045 初版误设固定移相的条件平均角度对称，核验失败。046 保留原门序与阈值，复现偏差，")
txt(L, 696, f"并用公平正负移相校准。{data['checks']} 项核对最大残差 {data['metrics']['max_error']:.3g}，已重放。开发结果不作独立确认。")
txt(L, 738, "相对信息与联合测量   Bartlett 等  quant-ph/0310009     ·     Fanizza 等  1906.10639", 9.5, grey)
txt(L, 758, "相位振幅放大   Høyer  quant-ph/0006031     ·     量子系综矩   Yao 等  2601.22005", 9.5, grey)
txt(L, 778, "证明、先例、范围与完整收据见 NativeDrifting 的量子漂移动力学文档 09、10。", 9.5, grey)
c.showPage()
c.save()

for name, n in [("results", 3), ("circuit", 1)]:
    path = OUT/(name+".pdf")
    pages = PdfReader(path).pages
    assert len(pages) == n
    body = "\n".join(page.extract_text() for page in pages)
    assert "角度" in body and "0.22395493" in body
    if n == 3:
        for value in (g0, g7, g14, bound):
            assert f"{value*1e6:.4f}" in body
    subprocess.run(["pdftoppm", "-r", "97", "-png", str(path), str(OUT/name)], check=True)
    print(path, n, "pages, extracted numeric checks passed")
