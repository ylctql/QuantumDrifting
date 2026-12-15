"""Rebuild after verifying 061 with research/run.py. ReportLab + pypdf + Poppler."""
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


five = record("061","bf1d0b7b444106bc","five",True)
arms = ["original","fixed","group","pooled"]
rows = {key:{row["n"]:row for row in five["rows"][key]} for key in arms}
data = {n:{key:series[n]["risk"] for key,series in rows.items() if n in series} for n in rows["original"]}
assert min(rows["pooled"]) == 1 and len(rows["pooled"]) == 11
assert all(data[n]["group"] > data[n]["pooled"] for n in rows["group"])
with (OUT/"risk.csv").open("w",encoding="utf-8-sig",newline="") as stream:
    table = csv.writer(stream)
    table.writerow(["method","n","teachers","students","reads","risk","centered","F24","F-96","F0","F12","F-12","extreme","adjacent"])
    for key in arms:
        for n,r in rows[key].items():
            table.writerow([key,n,n,2*n,r["reads"],r["risk"],r["centered"],*r["mean"],r.get("extreme"),r.get("adjacent")])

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
    txt(L+23, 38, "NATIVE DRIFTING     /     061     /     五相位先验", 10, teal, True)
    txt(R, 38, "2026.12.15     /     理论与确定性计算", 10, grey, False, "r")
    line(L, 52, R, 52)
    txt(L, 96, title, 24, ink, True)
    txt(L, 122, intro, 11.5, dark)
    line(L, 813, R, 813)
    txt(L, 834, "QuantumDrifting      /      NATIVE-061      /      bf1d0b7b444106bc      /      开发集", 9, grey)
    txt(R, 834, ("01   /   01" if standalone else f"{page:02d}   /   02"), 10, teal, True, "r")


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


def grid(y, methods, budgets, step=24):
    cols = [R-12-(len(budgets)-i-1)*83 for i in range(len(budgets))]
    box(L,y,R-L,step,ink)
    txt(L+10,y+16,"期望配对误差   /   轮数",10,"#ffffff",True)
    for x,n in zip(cols,budgets):
        txt(x,y+16,str(n),10,"#ffffff",True,"r")
    winners = {n:min(data[n][key] for _,key in methods) for n in budgets}
    for i,(label,key) in enumerate(methods):
        yy = y+(i+1)*step
        if i%2 == 0:
            box(L,yy,R-L,step,pale)
        txt(L+10,yy+16,label,10.2,dark)
        for x,n in zip(cols,budgets):
            value = data[n][key]
            best = value == winners[n]
            txt(x,yy+16,f"{value:.6f}",10.6,teal if best else ink,best,"r")
    line(L,yy+step,R,yy+step)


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



def overview():
    head(1,"把镜像相位放进真实评分","固定未知共享坐标。原两档保留七成概率，另加 0° 和 ±12° 各一成。所有后验重新计算。")
    badge(143,"五档中出现了两点拟合无法解释的角更新",
          "原写回、固定轴双碰撞和整批联测共 331 个预算点均违反镜像条件。分组校准同样违反，故要另比风险。")
    section(240,"01    同一输入与读出上限下的部署质量")
    grid(257,[("原固定步长","original"),("固定轴双碰撞","fixed"),("整批分组校准","group"),
              ("整批师生联测","pooled")],[16,32,62,64,160])
    dif = lambda n:100*(1-data[n]["pooled"]/data[n]["group"])
    para(402,f"初始风险 {five['blind']:.7f}，表内最低风险按未舍入值加粗。每轮一份教师、两份学生，总读出上限 N 位。",
         f"两种整批读出共用平行输入设置，需保存 3N 个数据位。64 轮时联测比所测分组方案降低 {dif(64):.2f}%，",
         f"160 轮降低 {dif(160):.2f}%。这是相对具体分组算法的数值，尚无针对最优分组测量的同幅度保证。",
         "在 11 个联测预算，最高教师自旋下两对关键标签的最优角均不同，故师生可分测量与有限纯交换",
         "树都会损失信息。自由选择整批输入、门深与噪声仍需另算。原规则的探针按当前学生角变化。")
    section(519,"02    固定核平方 MMD 梯度的必要条件")
    para(547,"记 F(h) 为给定相位差时，终点相对初始角的平均主值。若所有初始角共用同一光滑核，允许乘",
         "仅依赖学生的有限标量，并扣除匹配点偏置，平移平均后正负两侧的增量必须互为相反数。")
    r = rows["pooled"][64]
    badge(589,f"64 轮整批联测的镜像残差为 {r['centered']:.7f} 弧度",
          f"F(+12°) = {r['mean'][3]:.7f}，F(−12°) = {r['mean'][4]:.7f}。两者平均与 F(0°) = {r['mean'][2]:.7f} 不相等。")
    para(677,f"三种相干方案最小绝对残差 {five['metrics']['min_centered']:.9f} 弧度。不能据此排除多步算法或随记录改变的核。",
         "保真度核平方 MMD 仍等于真实配对误差的两倍，可以使用同一后验决策。")
    line(L,721,R,721)
    para(747,"原写回及固定轴各 160 项，联测 11 项，分组 7 项。确定性期望，非独立确认，无抽样区间。",
         "签名汇总   runs/NATIVE-061/bf1d0b7b444106bc/summary.json      /      dev      /      1 个单元",
         "推导与一般参数证明见笔记 23。两档原始对照及长期指数界见 NATIVE-060 报告。")


def circuit():
    head(2,"五档教师下的读出与写回","每条训练轨迹只抽一次未知旋转 R 和相位 h。各次独立抽取南北纬度，无标签、重放、逆、拒绝或重试。")
    section(160,"A    输入相同，读取的量不同")
    para(187,"平面半径 0.2。相对初始角 +24°、−96° 的概率为 0.496814、0.203186。其余三档各为 0.1。",
         "固定轴方案的学生都在初始角 +54° 方向。两种整批方案都保存 N 份教师和 2N 份学生。")
    wire(246,"T   教师",475)
    wire(276,"B   学生",475)
    wire(306,"C   学生",475)
    gate(152,232,72,58,"U(TB, a)")
    gate(248,262,78,58,"U(BC, −a)")
    gate(352,232,96,58,"TB 单态？",blue,pale)
    txt(488,258,"逐轮只测一位 Y",10,blue,True)
    txt(488,282,"保留经典历史",10,grey)
    para(347,"U(ij,a) = exp(−ia Sij)，a = arccos(1/3) / 2。固定轴统计单态次数。原写回改用随学生转动的探针，",
         "每步角增量为 0.26 × ((1 − 0.2 sin 36°) / 3 − Y)。两者均不跨轮保留量子态。")
    section(406,"B    整批分组校准与整批师生联测")
    wire(447,"2N 学生",593)
    wire(484,"N 教师",593)
    gate(149,433,157,28,"方向估计 POVM")
    line(308,447,335,447,teal)
    line(335,447,335,471,teal)
    line(339,447,339,471,teal)
    gate(317,470,153,28,"沿估计方向累加正计数")
    txt(412,437,"传递经典方向标签",10,teal)
    txt(495,474,"读计数",10,grey)
    wire(550,"N 教师",594)
    wire(587,"2N 学生",594)
    gate(149,536,119,28,"提取教师自旋 j")
    gate(295,536,129,65,"提取总自旋 L")
    gate(451,536,122,65,"仅读标签 (j,L)",blue,pale)
    para(629,"上图两组之间只发送经典结果。下图保留自旋扇区直至末次读出。两者均计入所有标签和读出位。",
         "N = 64 时，两者均有 192 个数据位，分组读 21 位，联合读 11 位。辅助量子位与编译深度另计。")
    badge(675,"后验策略共享同一条决策规则",
          "对每个相位求先验概率乘记录似然，再以这些权重对五个单位圆向量求和，取其辐角作为写回增量。")
    para(763,"部署只执行一次。重新等概率选纬度，零态依次经 Ry(纬度极角)、Rz(写回角) 和一次公共 R。",
         "理想逻辑线路，未将集体方向测量或自旋基变换计为单门。")


H = height
for standalone,name,pages in [(False,"results",[overview,circuit]),(True,"circuit",[circuit])]:
    path = OUT/(name+".pdf")
    c = Canvas(str(path),pagesize=(width,height),invariant=1)
    c.setTitle("五相位计分与同输入读出")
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
        for key in arms:
            assert f"{data[64][key]:.6f}" in full
        assert f"{rows['pooled'][64]['centered']:.7f}" in full
    subprocess.run(["pdftoppm","-r","83","-png",str(path),str(OUT/name)],check=True)
    print(name,len(document.pages),"pages verified")
