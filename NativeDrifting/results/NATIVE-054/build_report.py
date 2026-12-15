"""Rebuild after verifying 052-054 with research/run.py. ReportLab + pypdf + Poppler."""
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


base = record("052","e51193194bd11ad2","relative",True)
d = record("053","f145d82fc3cbfe08","asymmetry",True)
proof = record("054","518f5363c9d0eeca","fisher",True)
p = proof["nominal"]
g = d["actual"]["gain"]
assert abs(g - p["gain"][0]) < 1e-14 and d["posterior"]["gain"] > g
assert d["repeated"][4]["gain"] > g
assert all(p[k][1] < g for k in ("gradient","binary","sep","st"))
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
    txt(L+23, 38, "NATIVE DRIFTING     /     052    /    053    /    054", 10, teal, True)
    txt(R, 38, "2026.12.15     /     理论与精确矩阵", 10, grey, False, "r")
    line(L, 52, R, 52)
    txt(L, 96, title, 24, ink, True)
    txt(L, 122, intro, 11.5, dark)
    line(L, 813, R, 813)
    txt(L, 834, "QuantumDrifting      /      f145d82fc3cbfe08     +     518f5363c9d0eeca      /      开发复验", 9, grey)
    txt(R, 834, ("01   /   01" if standalone else f"{page:02d}   /   03"), 10, teal, True, "r")



from math import ceil


def lines(y, strings, size=11, step=20, color=dark):
    for j, value in enumerate(strings):
        txt(L, y+j*step, value, size, color)


def section(y, name):
    txt(L, y, name, 14, teal, True)


def million(value, bound=False):
    return f"{ceil(value*1e12)/1e6 if bound else value*1e6:.6f}"


def start(leaf=False):
    global c, H, standalone
    standalone = leaf
    H = height
    c = Canvas(str(OUT/("circuit.pdf" if leaf else "results.pdf")), pagesize=(width,H))
    c.setTitle("未知共享坐标下的双碰撞读出与梯度界")


def structure():
    head(3, "双碰撞的线路与角度写回", "所有输入共用同一未知旋转 R。训练者只能选择学生探针的输入，无法读取 R 的描述或使用逆。")
    section(168, "01    训练输入与测量")
    for i, label in enumerate(["T    匿名教师", "B    学生探针", "C    学生探针"]):
        y = 229+71*i
        txt(48, y+4, label, 11, dark, True)
        line(145, y, 530 if i < 2 else 427, y, grey, 1.2)
        box(155, y-16, 82, 32, pale)
        txt(196, y+4, "R 作用于 "+("v" if i == 0 else "b"), 10, dark, True, "c")
    for x,y,top,btm in [(292,229,"U(a)","T 与 B"),(397,300,"U(−a)","B 与 C")]:
        line(x,y,x,y+71,teal,2.3)
        for i in (0,71):
            box(x-6,y+i-6,12,12,teal)
        txt(x+10,y+30,top,11,teal,True)
        txt(x+10,y+47,btm,9,grey)
    box(470,211,85,107,light)
    txt(512,247,"单态投影",11,teal,True,"c")
    txt(512,270,"Y = 1 或 0",10,ink,True,"c")
    txt(512,293,"只读一位",10,dark,False,"c")
    line(555,264,609,264,teal,1.5)
    txt(581,253,"Y",11,teal,True,"c")
    txt(440,375,"训练后丢弃",10,grey)
    lines(419, ["v 为随机教师分支。两份 b 相同，赤道角均为 q + 54°。两次部分交换后，仅判定 TB 是否为单态。",
                f"U(a) = exp(−ia SWAP)       a = arccos(1/3) / 2 = {base['angle']:.8f} 弧度。末测可用复位辅助位和受控交换。"],10.6)
    line(L,462,R,462)
    section(498, "02    写回一个角度，部署时不保留训练态")
    txt(L,526,"匹配单态概率 p(0) = (1 − r sin 36°) / 3。角度增量为 0.26 × (p(0) − Y)。",11,dark)
    for i, label in enumerate(["三重态    Y = 0","单态    Y = 1"]):
        x = L+i*300
        box(x,545,284,76,light if i == 0 else pale)
        txt(x+15,569,label,11,dark,True)
        txt(x+15,602,f"{d['actual']['action'][i]:+.8f}  rad",18,teal if not i else ink,True)
    lines(652,["把实际角增量加到 q。部署时独立等概率抽取南、北分支，按对应纬度和新相位制备一位，",
               "经过同一旋转盒一次。无需再调用教师、执行逆、筛选输出或重试。"])
    section(721,"03    逻辑资源")
    lines(749,["每次训练使用教师一事件一份、学生两次正向、两次部分交换、一次二元投影。零额外重放。",
               "纯非破坏对照只允许二元交换投影及经典控制。每次读一位。两测上界额外允许一次读出。",
               "门耗时、复位、布线及量子内存另计。结果仅限理想原语及文中指定的末位翻转模型。"],10.3,18)


start()
head(1, "一次二元读出同时超过两条测量基线", "未知共享坐标下，以双纬度生成器的一步配对误差下降为指标。三份输入，倾斜探针，固定角写回。")
for i, (label, val) in enumerate([("双碰撞收益", million(g)),("两测上界",million(p["st"][1],True)),
                                 ("分组可分上界",million(p["sep"][1],True))]):
    x = L+200*i
    box(x,152,184,80,light if i == 0 else pale)
    txt(x+12,177,label,11,dark,True)
    txt(x+12,212,val,19,teal if not i else ink,True)
txt(L,255,"全部收益均按原值乘一百万，越大越好。上界向上取整到末位。每个方法只能写回一次。",10,grey)
section(296,"01    相同输入下的测量与更新")
rows = [
    ("镜像策略，129 个角选优",d["mirror_search"]["gain"],False,"精确正弦场"),
    ("师生分组可分，不限读数",p["sep"][1],True,"同界覆盖纯一测"),
    ("精确梯度，联合读一位",p["binary"][1],True,"最坏起点"),
    ("精确梯度，任意联合读出",p["gradient"][1],True,"最坏起点"),
    ("非破坏交换，至多两测",p["st"][1],True,"全历史与任意配对"),
    ("倾斜双碰撞，固定写回",g,False,"所有起点相同"),
    ("同记录自由后验决策",d["posterior"]["gain"],False,"核损失和 OT 可用")]
box(L,313,R-L,27,ink)
for x, label in [(49,"策略或受限类别"),(262,"证据"),(416,"收益"),(461,"适用范围")]:
    txt(x,331,label,10,"#FFFFFF",True,"r" if x==416 else "l")
for i,(label, value, bound, note) in enumerate(rows):
    y = 340+29*i
    best = not bound and value == max(z[1] for z in rows if not z[2])
    box(L,y,R-L,29,light if value==g else (pale if i%2 == 0 else "#FFFFFF"))
    for x, field in [(49,label),(262,"上界" if bound else "可达"),(416,million(value,bound)),(461,note)]:
        txt(x,y+19,field,10.5,teal if value==g else ink,best,"r" if x==416 else "l")
line(L,543,R,543)
lines(567,[f"初始误差 {d['initial']:.9f}，固定写回后 {d['actual']['risk']:.9f}。配对按两个分支的最优一一分派计算。"],10.4)
section(610,"02    优势到哪里为止")
lines(636,["测量类上界允许独立优化探针和角度。梯度类要求期望主值角对应固定核平方 MMD 的负梯度，",
           "可以乘仅依学生的有限标量。对每个起点先平均隐藏教师与测量结果，再取最差起点。",
           f"若允许五次非破坏测量，简单交替策略已达 {million(d['repeated'][4]['gain'])}。同记录自由决策也比固定写回好。",
           "两次额外相干门的成本尚未抵扣。当前数据不支持整段训练提速或全面超越核方法的结论。"],10.8)
lines(754,["全部为开发实例上的理论与精确矩阵结果。各卡单元均已验签和重放，未启用独立确认或硬件。",
           "证明及原始收据见量子漂移动力学文档 14 至 16。报告使用 052、053、054 三张工作卡。"],9.6,19,grey)
c.showPage()

head(2, "怎样检验高阶核梯度解释", "先对称化探针寻找同收益的反例，再检验一个盲更新最优角仍为零、径向信息有用的非对称先验。")
section(164,"01    同一条相位曲线")
lines(191,["两支 Bloch 向量的平面坐标是 r(cos m, sin m)，高度为 ±√(1−r²)。初始学生相位 q，记 h = m − q。",
           "训练教师只给一个匿名纯态。学生训练探针在盒前可任选双位联合输入，不保留额外净化。",
           "对称档 r = 1/2，h 等概率为 ±30°。随机翻转探针切向及写回符号，使平均更新回到纯正弦，",
           f"同时保留 {million(base['actual']['gain'])} 的百万倍收益。因此平均场不同，并不自动意味着收益不同。"],10.8)
section(300,"02    非对称先验下的必要条件")
lines(328,[f"主档 r = 1/5。h 为 +24° 或 −96°，前者概率 {d['prior'][0]:.7f}，满足 E sin h = 0，盲更新没有收益。",
           "任意一份教师态的实际平均动作只有常数及一次谐波。周期梯度总有一个起点失去径向分量。",
           "倾斜探针保留该分量。三点互易性缺口 %.8f，排除了任意阶固定核与多事件核的梯度表示。" %
           d["metrics"]["cycle_gap"]],10.7)
box(L,394,R-L,82,light)
txt(54,423,"V(h) = (0.26 / 15) × [sin(h + 36°) − sin 36°]",15,teal,True)
txt(54,452,f"区间 [−96°, 24°] 上的平均场收缩上界为 {d['contraction']:.7f}。另有驻点 108°，不保证全局收敛。",10.5,dark)
section(515,"03    放宽读出，再检验连续参数")
lines(542,[f"任意联合读出的切向 Fisher 信息上限为 4 − 2√3，矩阵复核为 {proof['fisher']['max_info']:.9f}。",
           f"同等最差起点收益要求平均场与受限梯度场的全域最大差至少为 {proof['metrics']['uniform_error']:.8f} 弧度。",
           "只对两个教师点拟合、利用历史或直接选择最优后验动作，不受这个一致距离约束。",
           f"对 r 从 0.19 至 0.21、已知末位翻转率从 0 至 0.2%，区间程序覆盖 {proof['cover']['boxes']} 个矩形。",
           "只校准匹配概率，保持偏角和步长，三条收益差仍为正。此项未模拟门噪声和坐标漂移。"],10.7)
section(679,"04    复核来源")
lines(706,["052    e51193194bd11ad2      对称基准与测量界            053    f145d82fc3cbfe08      非对称决策",
           "054    518f5363c9d0eeca      信息界和区间运算           详见各签名下的 summary.json",
           "相关研究    Bartlett 等  quant-ph/0310009     ·     Fiurášek 等  quant-ph/0202152",
           "Fanizza 等  1906.10639     ·     Paris  0804.2981     ·     Bagan 等  quant-ph/0508187"],9.6,20,grey)
c.showPage()
structure()
c.showPage()
c.save()
start(True)
structure()
c.showPage()
c.save()

for name, n in [("results",3),("circuit",1)]:
    path = OUT/(name+".pdf")
    pages = PdfReader(path).pages
    assert len(pages) == n
    body = "\n".join(p.extract_text() for p in pages)
    assert "双碰撞" in body and "0.61547971" in body
    assert all(f"{a:+.8f}" in body for a in d["actual"]["action"])
    if n == 3:
        assert all(million(x,b) in body for _,x,b,_ in rows)
        assert f"{proof['metrics']['uniform_error']:.8f}" in body
    subprocess.run(["pdftoppm","-r","88","-png",str(path),str(OUT/name)], check=True)
    print(name,n,"pages, numeric checks passed")
