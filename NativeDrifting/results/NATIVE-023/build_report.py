"""Build Chinese vector figures and report after qdm_scaling.py verify and diagnostic.py."""
from pathlib import Path
import hashlib
import json
import math
import os
import subprocess

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from pypdf import PdfReader

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
RUN = ROOT/"runs/NATIVE-023/8f53ac05fafcd185"
def read(name):
    return json.loads((RUN/name).read_text(encoding="utf-8"))

s, lock, status = map(read, ["summary.json", "prediction-lock.json", "status.json"])
spec = read("manifest.json")["spec"]
extra = json.loads((OUT/"diagnostic.json").read_text(encoding="utf-8"))
assert extra["signature"] == status["signature"] and status["state"] == "verified"
assert hashlib.sha256((RUN/"summary.json").read_bytes()).hexdigest() == extra["summary_sha256"]
assert len(extra["rows"]) == 216 and spec["split"] == "development"
assert s["comparison"]["decision"] == "inconclusive"
assert s["comparison"]["flags"] == ["unobserved-median"]
ns = spec["fit"]+spec["predict"]
rows = [s["sizes"][str(n)] for n in ns]
diag = [extra["table"][str(n)] for n in ns]
cap = spec["budgets"][-1]
def stats(r, arm="qdm", eps="0.1"):
    return r[arm]["thresholds"][eps]

def med(r, arm="qdm", eps="0.1"):
    return stats(r, arm, eps)["median"]

def hits(r, arm="qdm"):
    return stats(r, arm)["cumulative"][-1]

for x, r in zip(diag, rows):
    for j, arm in enumerate(("qdm","ot")):
        for b in (1048576, 2097152, cap):
            assert x[str(b)]["counts"][j] == stats(r,arm)["cumulative"][spec["budgets"].index(b)-1]
        assert x["self"]["both"] == 24

W,H = 990,732
L,R = 46,944
ink,muted,rule,soft = "#132F45","#465F70","#D4E0E6","#F1F6F9"
green,blue,orange,red = "#00796D","#255C94","#B64C20","#A03927"
mint,sand,white = "#E5F4EF","#FFF0E4","#FFFFFF"
fonts = Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"
for name, file in [("plain","msyh.ttc"), ("bold","msyhbd.ttc")]:
    pdfmetrics.registerFont(TTFont(name,str(fonts/file)))

def txt(x,y,t,size=15,color=ink,bold=False,align="left",limit=0):
    face = "bold" if bold else "plain"
    t = str(t)
    w = pdfmetrics.stringWidth(t,face,size)
    if limit and w>limit:
        if w>1.15*limit:
            raise ValueError((t,w,limit))
        size *= limit/w
        w = limit
    x -= w*{"left":0,"center":.5,"right":1}[align]
    if x < 0 or x+w>W+.1:
        raise ValueError((t,x,w))
    for ch in t:
        if ord(ch) not in pdfmetrics.getFont(face).face.charWidths:
            raise ValueError(("Missing glyph",ch,t))
    c.setFont(face,size)
    c.setFillColor(HexColor(color))
    c.drawString(x,H-y,t)

def mid(x,y,t,sz=15,col=ink,b=False,limit=0):
    txt(x,y,t,sz,col,b,"center",limit)

def line(x,y,x2,y2,col=rule,w=1,dash=False):
    c.setStrokeColor(HexColor(col))
    c.setLineWidth(w)
    c.setDash([5,4] if dash else [])
    c.line(x,H-y,x2,H-y2)
    c.setDash([])

def rect(x,y,w,h,col,r=0):
    c.setFillColor(HexColor(col))
    c.roundRect(x,H-y-h,w,h,r,fill=1,stroke=0)

def dot(x,y,r,col):
    c.setFillColor(HexColor(col))
    c.circle(x,H-y,r,fill=1,stroke=0)

def head(i,category,title,subtitle):
    txt(L,30,"QDM    /    量子过程生成",13,green,True)
    txt(R,30,f"NATIVE-023     /     {category}     /     {i:02d}",12,muted,True,"right")
    line(L,42,R,42)
    txt(L,81,title,28,ink,True,limit=R-L)
    txt(L,111,subtitle,16,muted,limit=R-L)
    line(L,692,R,692)
    txt(L,715,"有限副本模拟    /    两层随机 Ising 过程    /    每个尺寸 24 位教师",12,muted)
    txt(R,715,f"开发实验    ·    {RUN.name}",12,muted,False,"right")

def note(y,title,body):
    rect(L,y,R-L,64,soft,5)
    rect(L,y,4,64,green)
    txt(L+16,y+24,title,15,ink,True,limit=R-L-32)
    txt(L+16,y+48,body,14,muted,limit=R-L-32)

def table(top, labels, widths, cells, emph=None, rowh=30, fsize=14):
    assert sum(widths)==R-L, sum(widths)
    for i, items in enumerate([labels]+cells):
        y = top+i*rowh
        rect(L,y,R-L,rowh,ink if i==0 else (soft if i%2==0 else white))
        px=L
        for j, (val, w) in enumerate(zip(items,widths,strict=True)):
            selected = i>0 and emph and j in emph[i-1]
            mid(px+w/2,y+rowh/2+fsize*.35,val, fsize if i else fsize-.5,
                white if i==0 else green if selected else ink, bool(i==0 or selected), w-8)
            px += w
    line(L,top+(len(cells)+1)*rowh,R,top+(len(cells)+1)*rowh)

def overview():
    head(1,"核心结果","QDM 的达标成本先升后降",
         "7 比特时，花完预算也只有 8 组达标。到了 12 比特，连没学过目标的对照组也都能通过评分。")
    xs = [159+i*91.8 for i in range(len(ns))]
    txt(L,150,"正式训练   |   让至少 12 组达标，需要多少次测量？",19,ink,True)
    txt(R,150,"单位为万次，越低越省",14,muted,False,"right")
    base = 350
    scale = 146/(cap/1e4)
    rect(xs[7]-46,169,R-xs[7]+46,232,soft)
    for tick in (0, 200, cap/1e4):
        y = base-tick*scale
        line(113,y,R,y,rule,1,tick>0)
        txt(102,y+5,"上限" if tick>400 else str(tick),14,muted,False,"right")
    for x,n,r in zip(xs,ns,rows):
        v = med(r)
        top = base-(v or cap)/1e4*scale
        if v is None:
            rect(x-25,top,50,base-top,sand)
            for j in range(8):
                line(x-21,top+16+j*16,x+21,top+2+j*16,"#EBB996",2)
            line(x,base-22,x,top+4,orange,2.8)
            line(x,top+3,x-6,top+11,orange,2.8)
            line(x,top+3,x+6,top+11,orange,2.8)
        else:
            rect(x-25,top,50,base-top,green if n<=8 else blue,2)
        mid(x,top-10, f"{v/1e4:.1f}" if v else ">419.4",17,orange if not v else ink,True)
        mid(x,372,n,16,ink,True)
        mid(x,395,f"{hits(r)}/24",15,orange if hits(r)<12 else muted,hits(r)<12)
    txt(102,372,"比特",14,muted,False,"right")
    txt(102,395,"达标数",14,muted,False,"right")
    txt(L,424,"两份独立评分的误差都要连续两档不超过 0.10。橙色箭头只标下限，蓝色为预留的预测检验。",14,muted)
    line(L,440,R,440)
    txt(L,471,"事后检查   |   换成另一位教师，评分能看出差别吗？",19,ink,True)
    txt(R,471,"平均误差，越低越容易过关",14,muted,False,"right")
    def ypos(value):
        return 609-value*343
    rect(113,ypos(.1),R-113,609-ypos(.1),mint)
    for v in (.1,.2,.3):
        y = ypos(v)
        line(113,y,R,y,green if v==.1 else rule,1.2,True)
        txt(102,y+5,f"{v:.2f}",14,green if v==.1 else muted,v==.1,"right")
    pts = [(x,ypos(d["control"]["score"])) for x,d in zip(xs,diag)]
    for (x,y),(a,b) in zip(pts,pts[1:]):
        line(x,y,a,b,orange,2.4)
    for x,n,d,(_,y) in zip(xs,ns,diag,pts):
        dot(x,y,5,orange)
        mid(x,y-10,f"{d['control']['score']:.3f}",14,orange,True)
        mid(x,628,n,15,ink,True)
        h=d["control"]["both"]
        mid(x,651,f"{h}/24",15,orange if h else muted,h>0)
    txt(102,628,"比特",14,muted,False,"right")
    txt(102,651,"通过数",14,muted,False,"right")
    txt(L,680,"固定使用同尺寸的另一位教师，无须训练。通过数只统计两份评分都合格的组数，不计为正式训练达标。",14,muted)

def forecast():
    head(2,"成本与预测","一轮训练更贵了，但单轮成本无法预测达标总成本",
         "每轮依次更新全部门位置。能算出一轮的成本范围，但要跑多少轮，还取决于训练和评分。")
    txt(L,151,"首轮测量次数随比特数上升",19,ink,True)
    txt(R,151,"每个尺寸取 24 次独立诊断的均值，单位为万次",14,muted,False,"right")
    xs = [130+(n-2)*76 for n in ns]
    def yy(v):
        return 326-15.2*v
    for a, b, x, y in zip(ns,ns[1:],xs,xs[1:]):
        path=c.beginPath()
        for k,(n,px,g) in enumerate(((a,x,640),(a,x,1457.7992),(b,y,1457.7992),(b,y,640))):
            (path.lineTo if k else path.moveTo)(px,H-yy((6*n-2)*g/10000))
        path.close()
        c.setFillColor(HexColor(mint))
        c.drawPath(path,fill=1,stroke=0)
    for v in [0,5,10]:
        line(98,yy(v),916,yy(v),rule,1,True)
        txt(84,yy(v)+4,v,14,muted,False,"right")
    pts = [(x,yy(r["reads_per_gate"]*(6*n-2)/1e4)) for n,r,x in zip(ns,rows,xs)]
    for (a,b),(x,y) in zip(pts,pts[1:]):
        line(a,b,x,y,green,2.4)
    for (x,y),n,r in zip(pts,ns,rows):
        dot(x,y,4.5,green)
        mid(x,y-11,f"{r['reads_per_gate']*(6*n-2)/1e4:.2f}",15,green,True)
        mid(x,347,n,14,ink)
    txt(84,347,"比特",13,muted,False,"right")
    txt(111,192,"浅绿区为理论期望范围",14,green)
    txt(L,378,"两层共 6n - 2 个可移位位置。平均每位置约 640 至 1,458 次，实际首轮从 773 增至 1,166 次。",15,muted)
    txt(L,419,"用 2 至 8 比特拟合，三种模型都高估了 10 和 12 比特的成本",18,ink,True)
    data=[]
    for key, name in [("linear","线性"),("power","幂律"),("exp","指数")]:
        model=lock["models"][key]
        assert model["predicted_bins"] == [None,None]
        q=[1-a[-1] for a in model["probabilities"]]
        data.append([name]+[f"{v:.3%}" for v in q]+[">419.4",">419.4"])
    data.append(["实际观测"]+[f"{hits(r)/24:.0%}" for r in rows[-2:]]+[f"{med(r)/1e4:.1f}" for r in rows[-2:]])
    table(437,["依据","10 比特达标率","12 比特达标率","10 比特中位数（万次）","12 比特中位数（万次）"],
          [126,167,167,219,219],data,[[],[],[],[0,1,2,3,4]],29)
    txt(L,604,"达标率按 419.4 万次上限计算。中位数取至少一半训练达标的首个预算档。",14,muted)
    q=s["comparison"]
    note(619,f"小尺寸幂指数为 {q['alpha']:.2f}，95% 描述区间为 [{q['alpha95'][0]:.2f}, {q['alpha95'][1]:.2f}]。它无法预测大尺寸。",
         "7 比特的中位数未观测到，按预定规则结论为证据不足。目前不能用这一指数估算更大系统的训练成本。")


def sensitivity():
    head(3,"事后评分检查","12 比特时，给错了目标也能得高分",
         "同一个分数在不同规模上，可能代表不同的生成质量。这项检查只解释现象，不改变先前的判定。")
    txt(L,151,"为什么另一位教师也能通过？",19,ink,True)
    txt(L,181,"评分比较两组距离。第一组来自目标和生成器之间，第二组来自各自内部。两者越接近，误差就越小。",15,muted)
    txt(L,207,"12 比特的错配样本几乎都离得很远，连同一位教师自己产生的两个样本也相距很远。",15,muted)
    block=diag[-1]["control"]
    for i,(label,k) in enumerate([("目标与另一位教师之间","dpq"),("目标教师内部","dpp"),("另一位教师内部","dqq")]):
        y=234+32*i
        txt(L,y+13,label,15,ink)
        rect(270,y,582,14,soft)
        rect(270,y,582*block[k],14,orange if i==0 else blue)
        txt(R,y+13,f"{block[k]:.4f}",15,ink,True,"right")
    txt(L,345,"距离最大为 1。两倍组间距离减去两项组内距离，再除以目标离散度，得到平均误差约 0.078。",14,muted)
    txt(L,387,"用另一种直观检查，看样本到底像不像",19,ink,True)
    txt(L,415,"给两边各 128 个样本找总保真度最高的一对一配对。平均过程保真度越接近 1，配对后的过程越相似。",15,muted)
    cells=[]
    for key,label in [("self","同一目标重新抽样"),("qdm","QDM 训练终点"),("ot","小批 OT 训练终点"),("control","换成另一位教师")]:
        a=diag[-1][key]
        cells.append([label,f"{a['score']:.4f}",f"{a['both']}/24",f"{a['matched']:.4f}"])
    emph=[[],[],[],[]]
    for j,k in [(1,"score"),(3,"matched")]:
        vals = [diag[-1][arm][k]*(1 if k=="score" else -1) for arm in ("qdm","ot")]
        for idx,v in enumerate(vals):
            if v == min(vals):
                emph[1+idx].append(j)
    table(434,["12 比特对照","平均误差 S","两份评分同时通过","最佳配对的平均保真度"],
          [270,180,210,238],cells,emph,29)
    txt(L,603,"同一目标的两次独立抽样也不会完全一致。终点由各方法单独停下的时刻决定，粗体仅比较两训练臂的终点。",13,muted)
    note(619,"误差合格不保证生成样本与目标样本足够相似。",
         "每位目标与同尺寸的下一位教师错配，末位回到首位。错配仅作事后诊断，配对保真度也会受规模与面板大小影响。")

def comparison():
    head(4,"达标明细","同样的测量预算下，两种方法各有多少组达标？",
         "每个尺寸 24 对训练。每一对共用目标、初值、查询随机流、门顺序和评分样本。两种方法使用各自锁定的学习率与批量。")
    txt(L,147,"达标组数与测量次数中位数",18,ink,True)
    txt(R,147,"达标组数越多越好，测量次数越少越好",14,muted,False,"right")
    cells,emph=[],[]
    for n,r,d in zip(ns,rows,diag):
        budgets=[d[str(b)]["counts"] for b in (1048576,2097152,cap)]
        medians=[med(r,k) for k in ("qdm","ot")]
        marks=[]
        for j,p in enumerate(budgets):
            marks.extend(2+2*j+k for k,v in enumerate(p) if v==max(p))
        marks.extend(8+k for k,v in enumerate(medians) if v and v==min(x or math.inf for x in medians))
        gap=d["2097152"]
        ci=gap["ci95"]
        cells.append([n,f"{r['initial']:.3f}"]+sum(budgets,[])+[f"{v/10000:.1f}" if v else ">419.4" for v in medians]
                      +[f"{100*gap['gap']:+.0f}  [{100*ci[0]:+.0f}, {100*ci[1]:+.0f}]"])
        emph.append(marks)
    widths=[55,81,66,66,66,66,66,66,88,88,190]
    for x,w,label in [(L,136,"训练前"),(182,132,"104.9 万次"),(314,132,"209.7 万次"),
                      (446,132,"419.4 万次"),(578,176,"中位数（万次）"),(754,190,"209.7 万次达标率差")]:
        rect(x+1,164,w-2,29,soft)
        mid(x+w/2,184,label,13,blue,True)
    table(194,["比特","初始 S","QDM","OT","QDM","OT","QDM","OT","QDM","OT","百分点与配对区间"],
          widths,cells,emph,31,14)
    txt(L,530,"粗体为同一尺寸、同一预算或同一中位数比较下的较优项，并列均标出。未过半的中位数只报下限。",14,muted)
    txt(L,557,"区间为事后按同一教师配对重抽 10,000 次的 95% 百分位区间，差为 QDM 减 OT。全胜或全败会出现零宽度。",14,muted)
    txt(L,584,"以上限计，QDM 共 187/216 组达标，OT 为 176/216。混合不同尺寸会掩盖排名变化。",15,ink,True)
    note(619,"2 和 3 比特时 QDM 达标更多，5 至 8 比特时小批 OT 更早达标。",
         "10 和 12 比特时两法的达标次数都很高，错配教师也能通过。仅凭这个分数无法判断两法在大尺寸上谁学得更好。")

def gate(x,y,w,label,fill=soft,col=ink,h=37):
    rect(x,y-h/2,w,h,fill,4)
    mid(x+w/2,y+5,label,14,col,True,w-6)

def arrow(x,y,b):
    line(x,y,b,y,muted,1.4)
    line(b-6,y-4,b,y,muted,1.4)
    line(b-6,y+4,b,y,muted,1.4)

def circuit():
    head(5,"训练与生成线路","一次测量怎样变成学生的更新？",
         "两层开放链，n 个系统比特和 n 个参考比特。每次读取都重新制备一对寄存器。以下为并行的 n 对 Bell 测量。")
    txt(L,151,"1   全局过程重叠",18,ink,True)
    for y,label in [(200,"系统  |0…0>"),(273,"参考  |0…0>")]:
        txt(L,y+5,label,14)
        line(149,y,915,y,ink,1.3)
    for x in (250,669):
        line(x,200,x,273,ink,1.3)
        dot(x,200,4.5,ink)
        dot(x,273,10,ink)
        dot(x,273,8.5,white)
        line(x-9,273,x+9,273,ink,1.2)
        line(x,264,x,282,ink,1.2)
    for x in (169,704):
        gate(x,200,43,"H")
    gate(303,200,149,"源 U（P 或 Q）",mint,green)
    gate(471,200,157,"查询 V 的逆线路","#E4EFFA",blue)
    for y in (200,273):
        gate(773,y,83,"Z 测量",soft)
    rect(887,176,57,121,mint,6)
    mid(915,221,"全零",14,green,True)
    mid(915,246,"记 1",14,green,True)
    mid(915,271,"否则 0",13,green)
    txt(302,240,"同一匿名事件内允许重放",13,muted)
    txt(302,261,"P 为目标教师，Q 为冻结学生",13,muted)
    txt(L,317,"对所有位同时读零的概率为 |Tr(V†U)|² / 4ⁿ。一次读数付一次源正向、一次查询逆和 Bell 制备与读出。",14,muted)
    line(L,336,R,336)
    txt(L,367,"2   QDM 独立筛选两侧事件",18,ink,True)
    for x,w,name in [(L,171,"每侧独立抽新事件"),(246,181,"抽 N ~ Poisson(2)"),(456,200,"N 次全通过才保留"),(685,259,"正负移位各读 4 次")]:
        gate(x,405,w,name,mint,green)
        if x!=685:
            arrow(x+w+3,405,x+w+25)
    txt(L,451,"同一侧失败就重抽。N 为零时直接通过，N + 8 超过 128 时弃用。每个查询在两侧各收集 4 个接受事件。",14,muted)
    txt(L,478,"每个事件把正移位与负移位的成功次数相减，4 个差值相加除以 16。取教师侧减学生侧，再乘特征并平均 8 个查询。",14,muted)
    txt(L,504,"小批 OT 用一张 4 × 4 的表，每格读 8 次，按最大总重叠配对。每对正负移位各 8 次，成功次数之差除以 16。",14,muted)
    line(L,524,R,524)
    txt(L,555,"3   用 Adam 更新，再按新噪声生成随机线路",18,ink,True)
    for x,w,label in [(L,148,"抽三维噪声 z"),(223,182,"计算各门角度"),(434,292,"RX、RZ、相邻 RZZ，重复两层"),(755,189,"施加到新输入态")]:
        gate(x,593,w,label,"#E4EFFA",blue)
        if x!=755:
            arrow(x+w+3,593,x+w+25)
    txt(L,642,"学生每个门用 4 个系数。特征为 (1, x)/2，其中各分量 x = √2 cos(πz)。保留同一个 z 即可重放生成的过程。",14,muted)
    txt(L,667,"固定教师两层相同，每门有独立偏置和三路固定随机符号。学生两层独立可调，推理不再使用教师。",14,muted)


def ledger():
    head(6,"核验与边界","这次实验测了什么，花了多少？",
         "只核验已完成的开发实验。没有重新训练，未动用独立确认数据。记录的运行耗时约 3 分 22 秒，使用 12 个 CPU 进程。")
    txt(L,150,"训练与独立诊断分开计费",18,ink,True)
    keys = ["teacher","student","inverse","rejected","max_replay"]
    cells=[]
    for key,label in [("training","训练"),("diagnostics","诊断")]:
        b=s[key]
        assert b["teacher"]+b["student"]==b["inverse"]
        cells.append([label]+[f"{b[k]:,}" for k in keys]+[f"{sum(b[k] for k in ('bell_cx','student_cx','teacher_cx')):,}"])
    table(165,["用途","教师正向","学生正向","读数与逆执行","拒绝计数","重放峰值","逻辑 CX 总数"],
          [76,143,143,149,132,88,167],cells,rowh=31)
    for y,key,label in [(286,"training","训练"),(310,"diagnostics","诊断")]:
        a,b=s[key]["handles"]
        txt(L,y,f"{label}新事件数为教师 {a:,}、学生 {b:,}。每个教师事件最多允许 128 次，超过限制的候选数为 0。",14,muted)
    txt(L,335,f"精确评分计 {s['score_events']:,} 个事件，独立诊断另算 216 × 4,096 对初始重叠。事后复核只重用原有评分输入。",14,muted)
    line(L,352,R,352)
    txt(L,383,"从 432 条训练轨迹和 216 份独立诊断重新汇总",18,ink,True)
    details = [
        "每个尺寸 24 位教师。QDM 与小批 OT 都按门位置使用 Adam，学习率分别为 0.03 和 0.15，批量分别为 8 和 4。",
        "两臂用相同初值与评分面板。总预算为教师加学生正向读数，共 15 档，含被拒候选、重试和最后未完成的更新。",
        "两份面板各抽 128 个目标事件和 128 个学生事件。距离为过程不保真度的平方根。组内去对角，分母用 4,096 对另估。",
        "取连续两档两份面板都不超过 0.10 的第二档。未达标的训练在最后预算处保留，估计时计入未达标概率。",
        "按过线档的对数正态概率拟合三种曲线。小尺寸按教师重抽 400 次。留出区间固定小尺寸的模型，再重抽留出教师。",
        "留出平均对数概率为线性 -3.94、幂律 -8.10、指数 -12.04。幂律减指数为 3.94，95% 描述区间 [3.92, 3.97]。",
        "幂律的相对得分虽高于指数，两者的绝对预测都失败，幂指数区间也未落在预设的 [0.75, 2]。原判断维持证据不足。"]
    for j,t in enumerate(details):
        txt(L,414+26*j,t,14,muted,limit=R-L)
    note(613,"下一步先检验评分能否稳定区分正确和错误的目标，再比较训练成本。",
         "来源为封存工作卡、签名目录的 summary.json 和 prediction-lock.json。额外检查记录在归档目录的 diagnostic.json。")

def export(name,pages):
    global c
    c=Canvas(str(OUT/(name+".pdf")),pagesize=(W,H),invariant=True)
    c.setTitle("QDM 测量标度 · NATIVE-023")
    for fn in pages:
        fn()
        c.showPage()
    c.save()

def build():
    export("results",[overview,forecast,sensitivity,comparison,circuit,ledger])
    export("circuit",[circuit])
    pages=[p.extract_text() for p in PdfReader(OUT/"results.pdf").pages]
    assert len(pages)==6
    for r,d in zip(rows,diag):
        assert f"{hits(r)}/24" in pages[0]
        assert f"{d['control']['both']}/24" in pages[0]
        assert f"{d['control']['score']:.3f}" in pages[0]
        for arm in ("qdm","ot"):
            value=med(r,arm)
            assert (f"{value/1e4:.1f}" if value else ">419.4") in pages[3]
    for k in ("control","qdm","ot","self"):
        assert f"{diag[-1][k]['matched']:.4f}" in pages[2]
    assert f"{s['training']['inverse']:,}" in pages[-1]
    assert "证据不足" in pages[-1] and "12 比特" in pages[0]
    for source,page,name in [("results",1,"scaling"),("results",2,"forecast"),("circuit",1,"circuit")]:
        subprocess.run(["pdftoppm","-png","-scale-to","1980","-f",str(page),"-l",str(page),
                        "-singlefile",source+".pdf",name],check=True,cwd=OUT)
    print("Verified all nine widths, median budgets, negative controls, matching scores and training totals.")

if __name__ == "__main__":
    build()


