"""Rebuild after verifying 047-051 with research/run.py. ReportLab + pypdf + Poppler."""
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


pre = record("047","46b0c21e43dd0030","mixture",True)
bad = record("048","0692099dafadd733","centered",False)
v = record("049","712e32418c5463f7","centered",True)
d = record("050","8d2337428f73f67b","exchange",True)
s = record("051","6a3d9725591ecd82","simulation",True)
p = {r["limit"]:r for r in d["pure"]}
h = d["hybrid"]
seven = d["reference"]["seven"]["full"]["gain"]
g = p[6]["gain"]
assert d["optimal"][-1]["upper"] < seven < g < d["ideal"]["gain"]
assert abs(h[1]["gain"] - seven) < 1e-14 and h[2]["gain"] > seven
assert bad["metrics"]["max_error"] > 1e-9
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
    txt(L+23, 38, "NATIVE DRIFTING     /     047    —    051", 10, teal, True)
    txt(R, 38, "2026.12.15     /     理论与精确矩阵", 10, grey, False, "r")
    line(L, 52, R, 52)
    txt(L, 96, title, 24, ink, True)
    txt(L, 122, intro, 11.5, dark)
    line(L, 813, R, 813)
    txt(L, 834, "QuantumDrifting      /      8d2337428f73f67b    +    6a3d9725591ecd82      /      开发复验", 9, grey)
    txt(R, 834, ("01   /   01" if c._filename.endswith("circuit.pdf") else f"{page:02d}   /   03"), 10, teal, True, "r")



def section(y, title):
    txt(L, y, title, 14, teal, True)


def lines(y, values, size=11, spacing=19):
    for i, item in enumerate(values):
        txt(L, y+i*spacing, item, size, dark)


def node(x, y, w, a, b, hot=False):
    box(x, y, w, 55, light if hot else pale)
    txt(x+w/2, y+21, a, 11, teal if hot else ink, True, "c")
    txt(x+w/2, y+41, b, 10, dark, False, "c")


def circuit():
    section(166, "A    已知赤道平面   /   双事件中心化碰撞")
    for y, label in [(209, "事件一"), (274, "事件二")]:
        txt(L, y, label, 10.5, dark, True)
        line(82, y-4, 335, y-4, grey)
        node(95, y-31, 89, "同分支三份", "2 CNOT 压缩")
        node(202, y-31, 107, "独立替换 1/5", "本地制备 −q", True)
    line(335, 205, 335, 265, grey)
    line(335, 275, 335, 339, grey)
    line(309, 270, 409, 270, grey)
    line(409, 270, 409, 339, grey)
    txt(L, 343, "探针", 11, dark, True)
    txt(95, 343, "Bloch   (1, 0, 1) / √2", 11)
    line(224, 339, 614, 339, grey)
    for x in (335, 409):
        box(x-28, 324, 56, 30, teal)
        txt(x, 343, "U(π/4)", 11, "#FFFFFF", True, "c")
    node(472, 312, 150, "随机 X 或 Y", "记录轴 i 与符号 h", True)
    txt(439, 214, "U(a) = exp(−ia SWAP)", 11, dark, True)
    txt(439, 236, "两次使用同一探针", 11, grey)
    txt(439, 257, "不做后选择或重试", 11, grey)
    lines(394, ["读数 2h e_i 减去 (1 / (4√2), 0) 后除以 3/20。乘步长，加回 q 并投影到三角形。",
                "每次更新使用两个独立事件、六次教师正向，含四次重放。部署只按更新后概率抽支并制备一次。"], 10.6)
    line(L, 440, R, 440)
    section(474, "B    未知共享坐标   /   二元交换测量决策树")
    node(L, 494, 584, "对 A0 B0、A1 B1、A2 B2 各测一次二元交换，记单态数 k", "三重态保留内部相干。单态不再参与后续二元测量。", True)
    line(330, 549, 330, 586, grey)
    line(129, 566, 531, 566, grey)
    for x in (129, 531):
        line(x, 566, x, 586, grey)
    node(38, 586, 182, "k = 2 或 3", "已确定 J = 1 或 0")
    node(239, 586, 182, "k = 1", "剩余 (a,b) 与 (c,d)")
    node(440, 586, 182, "k = 0", "六条数据线都保留")
    for x in (129, 330, 531):
        line(x, 641, x, 659, grey)
    node(38, 659, 182, "直接结束", "按后验决定写回角度")
    node(239, 659, 182, "(a,d) → (a,b) → (a,d)", "遇单态即停，J = 0", True)
    node(440, 659, 182, "A0 B1 → A1 B2 → A2 B0", "遇单态即停，J = 1", True)
    lines(745, ["纯六测若始终未出现新单态，保留两个 J 的后验。写回角为 arctan(后验符号均值 × tan(π/6))。",
                "混合四测在 k = 0 时直接改用错配 Bell。k = 1 时只补测 (a,d)，未决则对原三对做完整 Bell。",
                "混合五测在 k = 1 时再补测 (a,b)，未决则测错配两对及已留出的单态。部署均为一次学生制备。"], 10.4)


def begin(name):
    global c, H
    H = height
    c = Canvas(str(OUT/(name+".pdf")), pagesize=(width, H))
    c.setTitle("相干碰撞的动力学与非破坏交换测量")


begin("results")
head(1, "怎样排除高阶 MMD 的梯度解释", "旧三分支任务仍有三阶解释。将师生差前置到两次独立碰撞，可在新权限下证明更强的分离。")
section(166, "01    原来的一次事件限制")
lines(193, ["教师匿名抽取一个三分支态并交三份副本。三份密度矩阵至多出现三次谐波，分支平均只留下",
            "常数和三倍角。每种固定仪器的无条件平均动作对输入态线性。再要求反射奇对称，更新就只有",
            "三倍角正弦，等于三阶 MMD 平方负梯度乘常数。增加交换门数不能改变这条限制。"])
section(282, "02    在碰撞前形成师生差")
lines(309, ["改用已知赤道上的九个态，按三个等边三角形分组，两个独立事件各给同分支三份。以三倍角",
            "的二维均值 m 和 q 表示教师与学生。压缩后，每个程序位独立以 1/5 概率换为本地位 −q。"])
box(L, 356, R-L, 86, light)
txt(55, 382, "d = m − q       J(x, y) = (−y, x)       V = d + (−ω + λ d_y) Jd", 14, teal, True)
txt(55, 410, f"ω = {v['omega']:.6f}       λ = {v['lam']:.6f}       步长 {v['step']:.6f}       精确场每步误差范数比上限 {v['metrics']['contract']:.6f}", 11, dark)
section(486, "03    三点互易性检验")
lines(512, ["若来自同一光滑对称距离的负梯度，即使再乘仅依学生的任意可逆矩阵，交换师生后的教师",
            "雅可比行列式比也必须沿路径相乘。在三个点 (−1/4, 0)、(0, 0)、(1/4, 0) 上比较两段与直达。"])
for i, (label, val) in enumerate([("正向绝对缺口", v["metrics"]["cycle_gap"]),
                                   ("反向绝对缺口", v["metrics"]["reverse_gap"]),
                                   ("复核最大残差", v["metrics"]["max_error"])]):
    x = 38+i*200
    box(x, 555, 184, 63, pale)
    txt(x+12, 577, label, 10, grey)
    txt(x+12, 604, f"{val:.6g}", 15, teal if i < 2 else dark, True)
lines(648, ["解析缺口在任意小的正间距上均非零。结果覆盖任意阶、任意多事件打包的固定核 MMD 平方。",
            "任意光滑极小损失也有障碍。可积性迫使匹配点 Hessian 行列式为负。允许教师相关反馈时，",
            "三阶梯度仍可复现此场。中心处估计方差迹，分开读数为 %.4f，探针为 %.4f。" %
            (v["center_trace_variance"]["separate"], v["center_trace_variance"]["probe"])])
lines(735, ["047 的未中心化场仍可由双事件核复现。048 检查误用了倒数方向，049 保留门槛并核对两个方向。",
            "开发签名    047   46b0c21e43dd0030      048   0692099dafadd733      049   712e32418c5463f7",
            "详见量子漂移动力学文档 11、12。无硬件、独立确认或训练加速结论。"], 9.5)
c.showPage()
head(2, "六次非破坏交换已超过七门方案", "同一匿名教师三份、学生三份。未知共享坐标，等先验 ±π/6，固定移相 +π/6。一次写回并独立部署。")
section(163, "01    配对误差下降量    /    数值越大越好")
lines(188, ["每行保留所有记录，独立选最优角度。初始误差 0.06698730。二元与 Bell 均列早停后的平均次数。"], 10.4)
rows = [("纯二元，最多五测", p[5], "区间最优"),
        ("七门加三对 Bell", dict(gain=seven, expected_st=0., expected_bell=3.), "主基线"),
        ("纯二元，最多六测", p[6], "可达"),
        ("纯二元，最多七测", p[7], "可达"),
        ("混合，最多四测", h[1], "双向模拟"),
        ("混合，最多五测", h[2], "严格支配")]
box(L, 207, R-L, 27, ink)
for x, label, align in [(50,"策略","l"), (320,"收益 × 10^6","r"), (407,"二元","r"),
                        (510,"Bell 对","r"), (609,"证据","r")]:
    txt(x, 225, label, 10.5, "#FFFFFF", True, align)
for i, (label, obj, kind) in enumerate(rows):
    best = obj["gain"] == max(o["gain"] for _, o, _ in rows)
    y = 234+29*i
    box(L, y, R-L, 29, light if best else (pale if i%2 else "#FFFFFF"))
    for x, val, align in [(50,label,"l"),(320,f"{obj['gain']*1e6:.6f}","r"),
                          (407,f"{obj['expected_st']:.4f}","r"),(510,f"{obj['expected_bell']:.4f}","r"),
                          (609,kind,"r")]:
        txt(x, y+19, val, 10.5, teal if best else ink, best, align)
line(L, 408, R, 408)
lines(432, [f"任意测量上限 {d['ideal']['gain']*1e6:.6f}，十四门可达。七门和六测的方向准确率均为 {p[6]['sign_accuracy']:.4%}，差别来自步长。"], 10.4)
section(478, "02    哪些限制决定结论")
lines(503, ["纯二元只允许对现有六线任选一对，投影为单态或完整三重态。没有额外末测。五测以内递推",
            f"遍历全部自适应选择，精确整数根区间给出上界 {d['optimal'][-1]['upper']*1e6+1e-8:.8f}。六测构造多于七门 {1e6*(g-seven):.6f}。",
            "混合类另可在末端测三对完整 Bell。最多四测与七门在每个总自旋扇区可互相模拟完整记录。",
            f"五测混合可模拟七门且配对收益多 {s['metrics']['strict_gap']*1e6:.6f}。等价范围限于共享 Haar 平均后的输入族。"])
section(615, "03    读出与成本")
lines(640, [f"原语价格记作二元测量 M、部分交换 U、完整 Bell 对 B。共同制备外，纯六测平均成本 {p[6]['expected_st']:.5f} M，",
            "最坏 6 M。七门成本 7 U + 3 B。须计中途读出、复位、反馈及路由，不能据此断言实机优劣。",
            "每侧正向 3 次含重放 2 次，无逆、无重试或后选。学生部署随机抽支后只执行一次。"])
lines(734, [f"050 逐路径核验 {d['checks']} 项。051 核验 {s['checks']} 项，四测混合模拟七门正向最大误差 {s['comparison'][0]['forward_error']:.3g}。",
            "两卡均为确定性开发，签名及重放通过。无采样置信区间。完整证明、协议与收据见文档 13。",
            "相关研究    Fanizza 等 1906.10639     ·     Brahmachari 等 2508.05046     ·     Franz 等 2604.06333"], 9.6)
c.showPage()
for output in ("results", "circuit"):
    if output == "circuit":
        begin(output)
    head(3, "双事件碰撞与六比特测量决策树", "A 和 B 属于两套不同的数据权限。A 用于检验梯度表示，B 用于比较一次部署的配对误差。")
    circuit()
    c.showPage()
    c.save()
    path = OUT/(output+".pdf")
    pages = PdfReader(path).pages
    assert len(pages) == (3 if output == "results" else 1)
    body = "\n".join(page.extract_text() for page in pages)
    assert "三重态" in body and "3/20" in body and "A0 B1" in body
    if output == "results":
        for _, o, _ in rows:
            assert f"{o['gain']*1e6:.6f}" in body
        assert f"{v['metrics']['cycle_gap']:.6g}" in body
    subprocess.run(["pdftoppm", "-r", "90", "-png", str(path), str(OUT/output)], check=True)
    print(output, len(pages), "pages, checks passed")
