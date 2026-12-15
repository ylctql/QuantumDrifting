"""Rebuild after verifying 062 to 068 with research/run.py. ReportLab + pypdf + Poppler."""
from pathlib import Path
import csv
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


sources = [
    ("062", "1fa480ea12ce4288", "frame"),
    ("063", "095de20ff2c9263b", "multiplicity"),
    ("064", "c1f92ec71e8ecf07", "tree"),
    ("065", "0041e0aa7503038f", "stream"),
    ("066", "ecd8e790e1cf1037", "refinement"),
    ("067", "cd90206cea2a5eac", "limits"),
    ("068", "6e13a064f6addba5", "mirror"),
]
group,short,swap,stream,split,limit,fields = (record(*key,True) for key in sources)
lo = {r["n"]:r for r in group["rows"]}
joint = {r["n"]:r for r in short["rows"]}
st = {r["n"]:r for r in swap["rows"]}
ref = {r["n"]:r for r in split["rows"]}
blocks = stream["rows"]
strong = limit["rows"]
def best(n,name):
    return min(r["risk"] for r in blocks if r["method"]==name and r["n"]==n)
assert all(joint[n]["risk"] < min(lo[n]["group_bound"],st[n]["lower"]) for n in (2,3))
assert all(abs(best(n,"group15")-r["base"]["risk"])<1.e-11 for n,r in ref.items())
assert all(best(n,"joint15")>best(n,"group15") for n in ref if n>=45)
assert all(r["gain"]>0 for r in ref.values())
methods = ["group64","full"]
def getrisk(key,n):
    column = {15:"one",30:"two"}[n]
    return min(r[key][column]["risk"] for r in strong)
def exponent(key):
    return max(r[key]["rate"] for r in strong)
assert len(fields["rows"])==28
protocol = read(ROOT/"research/protocols/NATIVE-068.json")
lookup = {("joint_short",n):r for n,r in joint.items()}
lookup.update({("refined",n):r["plus"] for n,r in ref.items()})
lookup.update({(f"{k}_{r['angle']}",n):r[k][s] for r in strong for k in methods for n,s in [(15,"one"),(30,"two")]})
for rec in protocol["settings"]["records"]:
    item = lookup[rec["name"],rec["n"]]
    assert item["mean"] == rec["mean"] and item["risk"] == rec["risk"]

with (OUT/"risk.csv").open("w",encoding="utf-8-sig",newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["card","method","kind","n","teacher","student","peak_cap","read_cap","bits","angle_deg",
                     "risk","mirror","F24","F-96","F0","F12","F-12"])
    def put(i,k,n,b,r,angle="",kind="attained"):
        writer.writerow([i,k,kind,n,n,2*n,20,n,b,angle,r["risk"],r.get("witness",""),*r.get("mean",[""]*5)])
    for n,r in lo.items():
        put(62,"parallel",n,r["bits"],r,r["beta"])
        put(62,"LOCC",n,"",dict(risk=r["group_bound"]),kind="lower_bound")
        put(63,"joint_short",n,joint[n]["bits"],joint[n],52)
    for n,r in st.items():
        put(64,"swap_tree",n,"",dict(risk=r["lower"]),kind="lower_bound")
    for r in blocks:
        put(65,r["method"],r["n"],r["bits"],r,r["angle"])
    for n,r in ref.items():
        for item in r["all"]["plus"]:
            put(66,"refined",n,5*(n//15),item,item["angle"])
    for r in strong:
        for k,b in [("full",12),("group64",15),("group72",16)]:
            for n,col in [(15,"one"),(30,"two")]:
                put(67,k,n,b*(n//15),r[k][col],r["angle"],"relaxed" if k=="group72" else "attained")

with (OUT/"rates.csv").open("w",encoding="utf-8-sig",newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["method","kind","block","angle_deg","reads_per_block","rate_per_round","phase_index_a","phase_index_b"])
    def rate(key,r,d,angle,b):
        writer.writerow([key,"relaxed" if b>d else "attained",d,angle,b,r["rate"],*r["pair"]])
    for r in stream["channels"]:
        rate(r["method"],r,r["depth"],r["angle"],r["reads"])
    for r in split["designs"]:
        rate("refined",r["rates_table"]["plus"],15,r["angle"],5)
    for r in strong:
        for k,b in [("full",12),("group64",15),("group72",16)]:
            rate(k,r[k],15,r["angle"],b)
    writer.writerow(["restart_swap_1_to_3","upper_bound",3,"","",max(x["upper"] for x in limit["trees"])+1e-9,"",""])
    writer.writerow(["known_frame","upper_bound","","","",limit["oracle"],"",""])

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
    txt(L+23, 38, "NATIVE DRIFTING     /     062 — 068     /     自由探针", 10, teal, True)
    txt(R, 38, "2026.12.15     /     理论与确定性计算", 10, grey, False, "r")
    line(L, 52, R, 52)
    txt(L, 96, title, 24, ink, True)
    txt(L, 122, intro, 11.5, dark)
    line(L, 813, R, 813)
    txt(L, 834, "QuantumDrifting      /      NATIVE-068      /      6e13a064f6addba5      /      开发集", 9, grey)
    txt(R, 834, ("01   /   01" if standalone else f"{page:02d}   /   04"), 10, teal, True, "r")


blue, violet = "#3766A6", "#78479A"


def section(y, label):
    txt(L,y,label,15,ink,True)


def para(y,*strings):
    for i,s in enumerate(strings):
        txt(L,y+18*i,s,10.9,dark)


def badge(y, title, explanation):
    box(L,y,R-L,60,light)
    box(L,y,3,60,teal)
    txt(L+15,y+23,title,13,teal,True)
    txt(L+15,y+44,explanation,10,dark)


def gate(x,y,w,h,s,color=teal,fill=light):
    box(x,y,w,h,fill)
    c.setLineWidth(.9)
    c.setStrokeColor(HexColor(color))
    c.rect(x,H-y-h,w,h,stroke=1,fill=0)
    txt(x+w/2,y+h/2+3.6,s,10,color,True,"c")


def wire(y,label,stop=602):
    txt(L,y+3.2,label,10,dark,True)
    line(131,y,stop,y,dark,1)


def dot(x,y):
    c.setFillColor(HexColor(teal))
    c.circle(x,H-y,3.6,fill=1,stroke=0)




def table(y,columns,xs,rows,step=26):
    for i,values in enumerate([columns]+rows):
        top = y+i*step
        if not i or i%2:
            box(L,top,R-L,step,ink if not i else pale)
        for j,(x,s) in enumerate(zip(xs,values)):
            bold = s.startswith("*")
            txt(x,top+step*.67,s.lstrip("*"),10.5,("#ffffff" if not i else teal if bold else dark),
                not i or bold,("l" if not j else "r"))
    line(L,top+step,R,top+step)


def opening():
    head(1,"固定坐标下，哪些优势能持续","每轮提供一份匿名教师、两份学生。双方可以自行设计探针。峰值 20 个逻辑量子位，总读出至多 N 位。")
    badge(146,"2、3 轮同时超越两条基线。任意长的 20 位策略仍未决。",
          "长期可证的范围包括明确的分组校准和每 1 至 3 轮释放量子态的纯交换树。持续保留量子态会改变上界。")
    section(244,"01    允许探针纠缠与历史反馈")
    table(260,["轮数","联测可达风险","分组风险下界","交换树风险下界","联测峰值 / 读出"],
          [49,216,350,490,609],
          [[str(n),f"*{joint[n]['risk']:.9f}",f"{lo[n]['group_bound']:.9f}",f"{st[n]['lower']:.9f}",
            f"{joint[n]['peak']} / {joint[n]['bits']}"] for n in [2,3]])
    para(361,"精确期望配对误差越低越好。加粗值严格低于两个下界。分组允许组内联合操作，组间只能传计费",
         "的经典结果。对纯交换允许换线、重测、保留已测线及提前停止。第 4、5 轮的分组界不足以判断。",
         f"初始风险 {group['blind']:.8f}。第 3 轮平行探针风险 {lo[3]['risk']:.8f}，跨自旋叠加程序才突破所算分组界。")
    section(453,"02    保持 20 位，重复处理 15 轮输入")
    choices = [("分组方向与计数",13,lambda n:best(n,"group15")),
               ("相干谱测量",4,lambda n:best(n,"joint15")),
               ("17 类相干细分",5,lambda n:ref[n]["plus"]["risk"]),
               ("分组加教师自旋",15,lambda n:getrisk("group64",n)),
               ("完整相干联测",12,lambda n:getrisk("full",n))]
    minval = {n:min(fn(n) for _,_,fn in choices) for n in (15,30)}
    table(470,["方案","每块读出位","15 轮风险","30 轮风险"],[50,300,462,607],
          [[label,str(bits)]+[("*" if fn(n)==minval[n] else "")+f"{fn(n):.9f}" for n in (15,30)]
           for label,bits,fn in choices])
    para(652,"完整联测与加强分组都可压缩教师和学生。两者共用逻辑位上限，标签和辅助位已计入峰值。",
         "这里比较四个探针角度中各自可达到的最低风险。尚未穷尽能持续保存量子态的任意策略。")
    badge(710,"另一个资源条件下，任意整批探针有严格分离定理",
          "若先提交整批程序并允许存储随 N 增长，则 N ≥ 15 时最优联合读出严格胜最优可分读出。15 轮足够用 60 位。")
    txt(L,794,"研究范围为五档开发先验、理想逻辑操作和确定性期望。未做独立确认、噪声模拟或设备实测。",9.7,grey)


def longrun():
    head(2,"多读一位，可以改变有限轮排名","分组先估计方向再计数。相干谱测量若只追求单块的最优后验，容易丢掉对下一块有用的信息。")
    section(160,"相对普通分组计数的误差改善   /   百万分之一")
    txt(L,186,"正值表示联测领先。两条线只与同一个普通分组策略比较。",10,grey)
    left,right = 88,591
    X = lambda n:left+(right-left)*(n-15)/105
    Y = lambda v:322-39*v
    for val in [-2,-1,0,1,2]:
        line(left,Y(val),right,Y(val),grey if val==0 else rule,1 if val==0 else .7)
        txt(left-9,Y(val)+3,str(val),10,grey,False,"r")
    for n in ref:
        txt(X(n),424,str(n),9.8,grey,False,"c")
    for idx,(tag,col) in enumerate([("4 位谱测量",orange),("5 位相干细分",teal)]):
        x = L+idx*153
        line(x,209,x+17,209,col,2)
        txt(x+22,212,tag,10,col,True)
        prev = None
        for n,r in ref.items():
            value = (best(n,"group15")-best(n,"joint15")) if not idx else r["gain"]
            pt = X(n),Y(1e6*value)
            if prev:
                line(*prev,*pt,col,2.1)
            c.setFillColor(HexColor(col))
            c.circle(pt[0],H-pt[1],3,fill=1,stroke=0)
            prev = pt
    txt(R,447,"总轮数 N",9.6,grey,False,"r")
    para(464,"第 45 轮起，4 位方案在所列预算被反超。5 位方案只细分一个计数，120 轮时仍低 0.000000113。",
         "若分组也保留教师自旋，17 类方案在 15 轮已被反超。完整联测需要读取更多标签。")
    section(521,"固定块反复使用时的误差衰减指数")
    rows = [("短块纯交换上界",max(t["upper"] for t in limit["trees"])+1e-9,grey),
            ("增强分组可达值",exponent("group64"),blue),
            ("完整联测可达值",exponent("full"),teal),
            ("已知坐标上界",limit["oracle"],grey)]
    for i,(s,v,col) in enumerate(rows):
        y = 551+i*26
        txt(L,y+4,s,10.3,dark)
        box(176,y-7,321,12,pale)
        box(176,y-7,321*v/.00023,12,col)
        txt(R-9,y+4,f"{v:.10f}",10.6,col,True,"r")
    para(665,"指数为负对数风险除以总轮数的极限，越大越好。有限 15、30 轮各选 52°，指数最优的菜单角为 96°。",
         "交换上界只覆盖每块 1 至 3 轮、读出不超块长、块间不保留量子态的自适应树。")
    badge(714,f"完整联测比增强分组的指数高 {(exponent('full')/exponent('group64')-1)*100:.2f}%",
          "即使直接公开坐标，任何方案的指数相对已实现的分组策略最多提高 7.88%。该比例不约束单个预算的风险差。")

def circuit():
    head(3,"如何把 45 个输入压到 20 位以内","固定 R 和教师档 h。每块 15 轮，每轮依次接收两个学生和一个匿名教师。各组按同一节奏接收。")
    section(160,"A    流式制备与压缩")
    for y,label in [(197,"学生程序"),(242,"教师流")]:
        wire(y,label,607)
    gate(132,182,143,30,"双对称寄存器   4 + 4")
    gate(297,182,109,30,"逐位发射与 R")
    gate(428,182,151,30,"压回两组自旋   8 位")
    gate(132,227,143,30,"南北纬度各半   1 位")
    gate(297,227,109,30,"耦合教师自旋")
    gate(428,227,151,30,"丢弃重数   只存 7 位")
    para(283,"学生在 0 至 15 自旋扇区叠加，磁数为零。发射时至多三个 4 位寄存器加一条线，另有 7 位教师。",
         "块末共 15 位。以下任选一种读出，辅助位分阶段释放并复用。无额外方向样本、重放、拒绝或逆。")
    line(L,322,R,322)
    section(353,"B    完整相干联测，每块 12 位")
    wire(390,"学生 8 位")
    wire(429,"教师 7 位")
    gate(140,415,106,28,"教师 j    3 位")
    gate(267,376,127,67,"联合 L    5 位")
    gate(417,376,158,67,"重耦合计数    4 位")
    para(471,"先读取自旋扇区，保留块内相干信息，再按重耦合矩阵测计数。三个标签合计 1,320 种可能结果。",
         "5 位版本在量子侧合并为 17 类后才读出。它保留普通分组的计数分布，不返回实际方向记录。")
    line(L,510,R,510)
    section(540,"C    加强分组，每块 15 位")
    wire(576,"学生 8 位")
    wire(618,"教师 7 位")
    gate(144,562,151,28,"方向估计    9 位",blue,pale)
    line(323,576,323,604,blue)
    line(327,576,327,604,blue)
    txt(350,568,"组间传递经典方向",10,blue)
    gate(304,604,267,28,"沿估计轴测教师自旋和计数   合并为 6 位",blue,pale)
    para(663,"方向与计数共享同一 R。对每块独立随机转动实验室测量网格，块间只保留所用标签的经典似然。",
         "将各档先验乘历次似然，取五个单位圆向量的加权和辐角，写回相对初始角的增量。")
    badge(708,"最终只部署一个学生态",
          "新抽纬度，零态依次经过 Ry(极角)、Rz(已写回的学生角)、公共 R。总自旋读出和压缩均为理想逻辑操作。")
    txt(L,792,"峰值按同时存活的逻辑量子位计算。编译用门数、物理复位、误差校正与退相干未计。",9.7,grey)


def kernels():
    head(4,"有限轮的角更新与长期核拟合","教师相位差为 +24°、−96°、0°、+12°、−12°，先验约为 0.496814、0.203186、0.1、0.1、0.1。")
    section(162,"01    匹配点和镜像点都在实际评分中")
    para(190,"记 F(h) 为给定真实相位差 h 时，终点相对起点的平均主值角。若在所有初始角上等于同一光滑",
         "固定核平方 MMD 梯度乘仅依赖学生的有限标量，再加常数，沿共同平移平均后必须满足",
         "E = | ( F(+12°) + F(−12°) ) / 2 − F(0°) | = 0。即使按预算更换固定核，该必要条件仍成立。")
    badge(246,f"28 项实际终点的最小镜像残差为 {fields['metrics']['min_witness']:.8f} 弧度",
          "含 4 个短预算、8 个细分预算和 16 个完整联测或加强分组结果。分组策略也违反条件，故它无法单独证明量子优势。")
    section(344,"02    当风险趋零，镜像差也必须消失")
    weights = fields["weights"]
    para(373,"五档都具有正先验。余弦损失给出 E² ≤ 15 × 风险 / 0.0007718073，终点均值逐档逼近真实差角。",
         "用球谐正定核的半平方 MMD 梯度 g(l,h) = sin(h) P′l(cos h)，五档极限可以由三个非负项表示。")
    box(L,409,R-L,45,pale)
    txt(L+15,437,"h = "+"  +  ".join(f"{w:.7f} g({k},h)" for w,k in zip(weights,fields["orders"])),12,teal,True)
    para(479,"该等式限本五档。它不保证同成本、同方差的测量实现。核后验优化、多步算法和历史自适应核",
         "均不受上述梯度反证约束。同记录的保真度核平方 MMD 等于配对损失的两倍，可共享最优决策。")
    section(540,"03    复核路径")
    txt(L,564,"每项 dev 分区 1 个正式单元。重建脚本先交叉核对实际条件均值和风险，详见实验笔记 24 至 30。",10,grey)
    for i,(num,sig,cell) in enumerate(sources):
        y = 593+i*23
        if not i%2:
            box(L,y-15,R-L,23,pale)
        txt(L+9,y+1,"NATIVE-"+num,10,teal,True)
        txt(168,y+1,f"runs/NATIVE-{num}/{sig}/summary.json",10,dark)
        txt(R-8,y+1,cell,10,grey,False,"r")
    para(762,"risk.csv 区分可达值、下界和超出预算的放宽对照。rates.csv 列出固定块指数以及两种理论上界。",
         "独立确认、任意跨轮量子策略的最优性及编译后的成本仍待检验。")


H = height
for standalone,name,pages in [(False,"results",[opening,longrun,circuit,kernels]),(True,"circuit",[circuit])]:
    path = OUT/(name+".pdf")
    c = Canvas(str(path),pagesize=(width,height),invariant=1)
    c.setTitle("固定共享坐标下的自由探针与跨轮相干测量")
    c.setAuthor("NativeDrifting")
    for draw in pages:
        draw()
        c.showPage()
    c.save()
    document = PdfReader(path)
    assert len(document.pages)==len(pages)
    full = "".join(page.extract_text() for page in document.pages)
    assert "方向估计" in full
    if not standalone:
        for n in (2,3):
            for val in (joint[n]["risk"],lo[n]["group_bound"],st[n]["lower"]):
                assert f"{val:.9f}" in full
        for _,sig,_ in sources:
            assert sig in full
        assert f"{exponent('full'):.10f}" in full
    subprocess.run(["pdftoppm","-r","83","-png",str(path),str(OUT/name)],check=True)
    print(name,len(document.pages),"pages verified")
