"""Rebuild after verifying 055-060 with research/run.py. ReportLab + pypdf + Poppler."""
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
    ("055", "bd8d9e806b511535", "history"),
    ("056", "c78175399b8c807a", "rates"),
    ("057", "907dfb74ea4b474f", "pooled"),
    ("058", "dcc35dde96fc0fa7", "fields"),
    ("059", "ac2ee35065c42695", "blocks"),
    ("060", "49a939867220e2cd", "calibration"),
]
a,b,pool,kernel,blocks,group = (record(*key,True) for key in sources)
curves = a["curves"]
pooled = {r["n"]:r for r in pool["rows"]}
data = {}
for r in group["rows"]:
    n = r["n"]
    row = dict(n=n,teacher=n,student=2*n,read_cap=n,local_k=a["k"][n])
    row.update({key:series[n] for key,series in curves.items()})
    row["adaptive_parallel_bound"] = max(row["coherent_lower"], b["curve"][n] if n < len(b["curve"]) else 0)
    row.update(student_group=r["stage"],group_k=r["k"],group_batch=r["batch"],batch_bits=r["bits"])
    for size,res in blocks["rows"].items():
        for field in ("curve","bounds","reads"):
            row[f"block{size}_{field}"] = res[field][n]
    assert abs(row["block2_curve"]-r["two"]) < 1e-12
    row.update(pooled=pooled.get(n,{}).get("risk"),pooled_bits=pooled.get(n,{}).get("bits"))
    for name,fields in kernel["rows"].items():
        item = next((v for v in fields if v["n"] == n),None)
        if item:
            assert abs(item["risk"]-row[dict(original="original",fixed="coherent_fixed",pooled="pooled")[name]]) < 1.e-11
        row[name+"_centered"] = item["centered"] if item else None
        row[name+"_w4"],row[name+"_w9"] = item["coeff"] if item else (None,None)
    data[n] = row
assert len(data) == 160
assert all(data[n]["local"] < data[n]["adaptive_parallel_bound"] for n in range(62,161))
assert all(data[n]["coherent_adaptive"] < data[n]["local"] for n in range(1,62))
assert all(r["coherent_adaptive"] < r["st_lower"] for r in data.values())
assert all(r["student_group"] < r["block2_curve"]-r["block2_bounds"] for n,r in data.items() if n >= 67)
assert all(r["group_batch"] < r["block2_curve"]-r["block2_bounds"] for n,r in data.items() if n >= 13)
with (OUT/"risk.csv").open("w",encoding="utf-8-sig",newline="") as stream:
    writer = csv.DictWriter(stream,fieldnames=list(data[1]))
    writer.writeheader()
    writer.writerows(data.values())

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
    txt(L+23, 38, "NATIVE DRIFTING     /     055 — 060     /     固定共享旋转", 10, teal, True)
    txt(R, 38, "2026.12.15     /     理论与确定性计算", 10, grey, False, "r")
    line(L, 52, R, 52)
    txt(L, 96, title, 24, ink, True)
    txt(L, 122, intro, 11.5, dark)
    line(L, 813, R, 813)
    txt(L, 834, "QuantumDrifting      /      NATIVE-060      /      49a939867220e2cd      /      开发集", 9, grey)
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


def overview():
    head(1,"坐标固定后，逐轮双碰撞失去长期优势","同一未知旋转贯穿训练。分立测量用早期读数学习一根方向轴，余下预算直接测教师。")
    badge(145,"第 62 轮，逐位校准首次越过平行探针双碰撞的风险下界",
          "限所列三轴校准菜单。原固定步长在第 20 轮就被自适应非破坏交换反超，第 22 轮被逐位校准反超。")
    left,right,top,bottom = 88,610,262,444
    X = lambda n:left+(right-left)*n/160
    Y = lambda y:bottom-y*(bottom-top)/.008
    series = [("原固定步长","original",grey),("自适应双碰撞","coherent_adaptive",orange),
              ("逐位校准","local",teal),("两组各自整批","group_batch",blue)]
    for x,(label,key,col) in zip([L,172,330,474],series):
        line(x,233,x+17,233,col,2.5)
        txt(x+23,237,label,10,col,True)
    for y in [0,.002,.004,.006,.008]:
        line(left,Y(y),right,Y(y),rule,.7)
        txt(left-8,Y(y)+3,f"{y:.3f}",9,grey,False,"r")
    for n in [0,20,40,60,80,100,120,140,160]:
        txt(X(n),bottom+17,str(n),9,grey,False,"c")
    c.setDash(3,3)
    line(X(62),top,X(62),bottom,grey,.8)
    c.setDash()
    txt(X(62)+6,top+15,"N = 62",9,grey,True)
    for label,key,col in series:
        points = [(X(n),H-Y(row[key])) for n,row in data.items() if row[key] is not None]
        if key!="group_batch":
            points.insert(0,(X(0),H-Y(a["initial"])))
        path = c.beginPath()
        path.moveTo(*points[0])
        for point in points[1:]:
            path.lineTo(*point)
        c.setStrokeColor(HexColor(col))
        c.setLineWidth(1.9)
        c.drawPath(path)
    txt(L,485,"横轴为总轮数 N，各预算单独选策略。纵轴越低越好。整批分组在 13 轮起满足读出上限。",10,grey)
    section(524,"每轮只读一位，跨轮只保留经典记录")
    grid(542,[("原固定步长","original"),("自适应交换","st_adaptive"),("自适应双碰撞","coherent_adaptive"),
              ("逐位校准","local")],[16,32,62,64,160])
    para(690,"每轮一份匿名教师、两份学生。平面半径 0.2，相位差固定为 +24° 或 −96°，前者先验概率 0.709735。",
         "表内按未舍入风险加粗最低值。自适应策略依据历史选正负探针，终点使用后验最优角。",
         f"初始风险 {a['initial']:.7f}。原步长 0.26 在 56 轮达到自身最低值 {data[56]['original']:.7f}，随后上升。",
         "逐轮双碰撞在 160 个预算都优于每轮一次、跨轮无量子记忆的纯交换下界。")
    txt(L,786,"开发先验上的期望计算，未做设备测试或独立确认。跨轮量子存储的影响见第 2 页。",10,grey)


def resources():
    head(2,"允许保存量子态后，优势取决于存储规模","比较双方都可使用的量子操作。计费包含校准、丢弃的输入和最终读出的全部标签。")
    grid(148,[("逐位校准","local"),("学生组先校准","student_group"),("两轮相干块","block2_curve"),
              ("两组各自整批","group_batch"),("整批师生联测","pooled")],[16,32,64,96,160])
    para(317,"整批联测在表内各列最优。两轮块每次保存 6 个数据位，学生组先校准的用量随预算选择。",
         "先校准在 67 至 160 轮中有 93 个预算超过预定差值 0.0000001。第 68 轮仅领先约 0.000000043。",
         "两组各自整批在 13 至 160 轮均胜两轮块。若整批保留量子态，分组测量是更强的对照。")
    section(404,"达到期望误差 0.002 的成本")
    box(L,421,R-L,24,ink)
    positions = [50,273,357,428,606]
    def table_row(y,values,header=False):
        for i,(x,s) in enumerate(zip(positions,values)):
            txt(x,y,str(s),10.2,"#ffffff" if header else dark,header,"l" if i==0 else "r")
    table_row(437,["策略","教师 / 轮","学生","读出位","峰值数据位或存储说明"],True)
    methods = [("原固定步长","original"),("自适应交换","st_adaptive"),("自适应双碰撞","coherent_adaptive"),
               ("逐位校准","local"),("两轮相干块","block2_curve"),("学生组先校准","student_group"),
               ("两组各自整批","group_batch"),("整批师生联测","pooled")]
    for i,(label,key) in enumerate(methods):
        yy = 445+i*22
        if i%2==0:
            box(L,yy,R-L,22,pale)
        n = next((n for n,r in data.items() if r[key] is not None and r[key]+
                  (r["block2_bounds"] if key=="block2_curve" else 0)<=.002),None)
        if n is None:
            values = [label,"未达","—","—","160 轮内未达标"]
        else:
            r = data[n]
            mem = {"block2_curve":6,"student_group":2*r["group_k"],"group_batch":3*n,"pooled":3*n}.get(key,"跨轮无存储")
            bits = {"group_batch":r["batch_bits"],"pooled":r["pooled_bits"],"block2_curve":r["block2_reads"]}.get(key,n)
            values = [label,n,2*n,bits,mem]
            if key=="pooled":
                values[1] = str(n)+" *"
        table_row(yy+15,values)
    line(L,621,R,621)
    txt(L,641,"* 整批联测只核算了 24 个预算，所列为其中最早达标点。其余方法扫描 1 至 160 轮。辅助位另计。",9.7,grey)
    r = data[64]
    badge(662,f"64 轮整批联测比所测分组方案降低风险 {(1-r['pooled']/r['group_batch'])*100:.2f}%",
          f"两者均需 192 个数据位。联合读出 {r['pooled_bits']} 位，分组读出 {r['batch_bits']} 位。实际最优分组策略可能更接近联测。")
    para(748,"在同一整批平行输入上，教师自旋 j 和联合自旋 L 给出充分统计量。任何师生可分读出和",
         "有限次纯交换投影树都会混合不同后验。严格性不覆盖改选整批输入，也不保证固定百分比优势。",
         "两轮块风险含插值，误差上界小于 0.000000050。门深度、退相干和实际运行时间尚未比较。")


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


def circuit():
    head(3,"哪些信息能留到下一轮","未知旋转 R 在全程固定。教师每次等概率选南北纬度。无标签、额外参照、重放、逆操作、拒绝或重试。")
    section(163,"A    逐轮双碰撞，只保留经典结果")
    for y,s in zip([199,229,259],["T   教师","B   探针","C   探针"]):
        wire(y,s,455)
    gate(154,185,69,58,"U(TB, a)")
    gate(245,215,75,58,"U(BC, −a)")
    gate(345,185,83,58,"TB 单态？",blue,pale)
    txt(470,210,"一位 Y，更新历史",11,teal,True)
    txt(470,231,"其余量子态丢弃",10,grey)
    txt(470,263,"B、C 同一纯态",10,grey)
    para(298,"U(ij, a) = exp(−ia Sij)，Sij 为交换，a = arccos(1/3) / 2。原规则选相对当前角 +54° 的探针。",
         "原角增量为 0.26 × (p0 − Y)，p0 = (1 − 0.2 sin 36°) / 3。自适应版改选初始区分轴的正负方向。")
    line(L,335,R,335)
    section(364,"B    逐位校准，把固定方向写进经典记录")
    gate(L,384,138,36,"学生沿 X、Y、Z 测量")
    gate(201,384,110,36,"归一化三轴均值")
    gate(336,384,127,36,"沿估计轴测教师")
    gate(488,384,134,36,"共同旋转后验积分",blue,pale)
    for x in [176,311,463]:
        line(x,402,x+25,402,dark)
        line(x+20,399,x+25,402,dark)
        line(x+20,405,x+25,402,dark)
    para(444,"每轴测 k 份学生。前 3k 轮丢弃教师，余下 N − 3k 轮只测教师。按预算选 k = 1 至 9，另可盲猜。",
         "同一方向误差影响整串教师结果。若每轮重新抽取 R，校准失效，风险回到初始值。")
    line(L,482,R,482)
    section(512,"C    两轮相干块，以两位相位估计读取四个标签")
    wire(549,"辅助 0    |0〉")
    wire(581,"辅助 1    |0〉")
    wire(622,"2T + 4 学生",410)
    for y in [549,581]:
        gate(145,y-12,34,24,"H")
    for x,y,s in [(230,549,"U"),(302,581,"U²")]:
        line(x,y,x,610,teal,1.1)
        dot(x,y)
        gate(x-22,608,44,28,s)
    gate(354,535,96,60,"逆 QFT(4)")
    gate(475,535,66,60,"测量 Z",blue,pale)
    txt(565,570,"2 位",11,blue,True)
    txt(424,626,"块末释放数据，块间传后验",10,grey)
    para(663,"在平行学生支撑上，U = exp(iπH / 2)，H = (J² + 2I − J²_T) / 2。辅助位方框 H 表示 Hadamard 门。",
         "码 0、1、2、3 依次对应 (j,L) = (0,2)、(1,1)、(1,3)、(1,2)。末余一轮用单轮总自旋标签。",
         "哈密顿量含 14 个交换项，精确受控演化的门数尚未确定。已用 64 维数据矩阵核对读出。")
    badge(729,"末次部署只制备一个学生态",
          "按后验圆均值或原规则写回角 q。等概率选纬度，从零态做 Ry(纬度极角)、Rz(q)，再经过一次 R。")


def limits():
    head(4,"长期界与高阶 MMD 给出不同的判据","长期界比较读数包含的信息。核梯度检验比较角更新的函数形式。评分损失可以由双方共享。")
    section(163,"01    基线可以逐渐学到什么")
    r = data[62]
    para(191,f"62 轮中先用 18 位校准，44 位读教师，风险 {r['local']:.10f}。逐轮平行双碰撞即使自适应选",
         f"任意方向与终点动作，风险仍至少 {r['adaptive_parallel_bound']:.10f}。下界使用八段似然放宽与 4096 等分凹插值。",
         "长期改用约 1/5 的读数校准学生轴，余下测教师并多数判决。误差指数取负自然对数除以轮数。")
    rates = b["rates"]
    badge(248,f"逐位校准的指数下界 {rates['separable_lower']:.8f}    >    逐轮不变仪器的上界 {rates['invariant_upper']:.8f}",
          "指数越大，误差下降越快。后者每轮只收一位教师和两位学生，完整读数对共同旋转不变，跨轮只留经典信息。")
    para(334,"下界来自校准误差和教师误判的联合概率，上界来自中点似然及条件方向信息界。该推导允许",
         "逐轮纠缠探针和历史反馈。保存量子态或直接记录实验室方向时，不能沿用这个上界。")
    section(395,"02    为什么两个相位仍能被高阶核拟合")
    witness = kernel["metrics"]["min_centered"]
    para(421,"对整个相位圆，固定光滑平方 MMD 梯度乘仅依赖学生的有限标量，若平移协变，就必须是奇函数。",
         "原碰撞的条件均值含有非零偶分量。对原写回、固定轴后验与整批联测后验，共检验 344 个终点。",
         f"即使扣掉相位差为零处的偏置，仍检出偶分量，最小见证为 {witness:.6f} 弧度。",
         "只在 +24° 和 −96° 计分时，四阶与九阶勒让德核的非负组合可以按预算逐一拟合全部均值。",
         "这种拟合未复现动作分布和测量成本，也没有给出一套固定权重贯穿训练。另查两轮块的 10 个预算，",
         "结论一致。保真度核平方 MMD 恰为配对损失的两倍，同一读数下两者可以共用后验决策。")
    section(564,"03    复核路径")
    para(591,"每卡 dev 分区一个单元。签名目录下的 summary.json 和对应单元收据用于重建报告。")
    for i,(num,sig,cell) in enumerate(sources):
        y = 615+22*i
        if i%2==0:
            box(L,y-14,R-L,22,pale)
        txt(L+10,y+1,"NATIVE-"+num,10,teal,True)
        txt(176,y+1,f"runs/NATIVE-{num}/{sig}/summary.json",10,dark)
        txt(R-10,y+1,cell,10,grey,False,"r")
    para(767,"各预算对同一先验取确定性期望，无抽样置信区间。risk.csv 空白表示未测或不满足读出上限。",
         "推导见实验文档 17 至 22。独立确认、未知先验、编译后噪声和同量子存储上限的最优策略仍待检验。")


H = height
for standalone,name,pages in [(False,"results",[overview,resources,circuit,limits]),(True,"circuit",[circuit])]:
    path = OUT/(name+".pdf")
    c = Canvas(str(path),pagesize=(width,height),invariant=1)
    c.setTitle("固定共享坐标下的多轮碰撞与校准" if not standalone else "双碰撞、校准与相位估计")
    c.setAuthor("NativeDrifting")
    for draw in pages:
        draw()
        c.showPage()
    c.save()
    document = PdfReader(path)
    assert len(document.pages)==len(pages)
    full = "".join(page.extract_text() for page in document.pages)
    assert "相位估计" in full
    if not standalone:
        for key in ("coherent_adaptive","local","original","pooled","group_batch","block2_curve"):
            assert f"{data[64][key]:.6f}" in full
        for _,digest,_ in sources:
            assert digest in full
        assert f"{data[62]['adaptive_parallel_bound']:.10f}" in full
    subprocess.run(["pdftoppm","-r","83","-png",str(path),str(OUT/name)],check=True)
    print(name,len(document.pages),"pages verified")
