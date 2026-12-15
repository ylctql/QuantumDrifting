"""NATIVE-026. After research/t_scaling.py verify, build the Chinese figures from the verified receipts.
Drawing primitives and unchanged Bell circuit adapted from results/NATIVE-023/build_report.py.
Run with ReportLab, pypdf, Microsoft YaHei and Poppler. No training or refitting.
"""
from pathlib import Path
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from pypdf import PdfReader

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
RUN = ROOT/"runs/NATIVE-026/f9ec915fb34c1726"
sys.path.insert(0,str(ROOT/"research"))
from curve_progress import Progress


def read(name):
    return json.loads((RUN/name).read_bytes())


def digest(obj):
    return hashlib.sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True,allow_nan=False).encode()).hexdigest()


s, lock, status, man = map(read, ("summary.json","prediction-lock.json","status.json","manifest.json"))
spec = man["spec"]
ns = spec["fit"]+spec["predict"]
rows = [s["sizes"][str(n)] for n in ns]
cap = spec["budgets"][-1]
nrep = spec["teachers"]
assert hashlib.sha256((RUN/"summary.json").read_bytes()).hexdigest() == "19da19ba844509f3bc26682661684e2f562a2659903aaf6d14ebc01e6f3bfbe1"
assert status["stage"]=="verified" and digest(man)==status["signature"] and spec["split"]=="development"
assert s["comparison"]["flags"]==["unobserved-median"] and s["comparison"]["decision"]=="inconclusive"
assert nrep==24 and cap==2**25 and spec["epsilon"]==.10 and len(spec["budgets"])==21
assert len(list(RUN.glob("n*-t*-*.json")))==432 and s["training"]["inverse"]==432*cap


def gate_stats(r,arm="qdm",eps="0.1"):
    return r[arm]["thresholds"][eps]


def med(r,eps="0.1"):
    return gate_stats(r,eps=eps)["median"]


def hits(r,arm="qdm"):
    return gate_stats(r,arm)["count"]


def at_median(n,r):
    # Mean completed sweeps over ALL 24 runs at the common empirical 50% budget.
    m=med(r)
    j=spec["budgets"].index(m)
    sweeps=r["qdm"]["mean_updates"][j]/(6*n-2)
    return sweeps,m/sweeps


def cross_check():
    initial=[]
    with Progress("Audit paths",432) as bar:
        for n,r in zip(ns,rows):
            values=[]
            for arm in ("qdm","ot"):
                observed=[]
                for i in range(nrep):
                    obj=read(f"n{n:02}-t{i:03}-{arm}.json")
                    b=obj["body"]
                    assert obj["sha256"]==digest(b) and b["key"]==[n,i,arm] and b["signature"]==status["signature"]
                    state=b["state"]
                    path=state["path"]
                    assert [p["cap"] for p in path]==spec["budgets"]
                    ok=[all(v["T"]<=spec["epsilon"] for v in x["panels"]) for x in path]
                    observed.append(next((x["cap"] for j,x in enumerate(path) if j and ok[j-1] and ok[j]),math.inf))
                    if arm=="qdm":
                        values.extend(v["T"] for v in state["diag"]["initial"])
                    bar.advance()
                g=gate_stats(r,arm)
                assert g["cumulative"]==[sum(v<=x for v in observed) for x in spec["budgets"][1:]]
                assert (g["median"] or math.inf)==sorted(observed)[11]
            initial.append(statistics.mean(values))
    assert [hits(r) for r in rows]==[24,22,24,21,8,0,0,0,0]
    assert all(r["controls"]==dict(initial=0,wrong=0,oracle=24) and not hits(r,"ot") for r in rows)
    assert all(x["predicted_bins"]==[None,None] for x in lock["models"].values())
    assert all(640<=r["first_sweep"]/(6*n-2)<=1458 for n,r in zip(ns,rows))
    assert [sum(gate_stats(r,eps=k)["count"] for r in rows[5:]) for k in ("0.2","0.3")]==[1,1]
    return initial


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
    txt(R,30,f"NATIVE-026     /     {category}     /     {i:02d}",12,muted,True,"right")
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


def xq(n):
    return 141+(n-2)*77


def pathline(xs,ys,col,width=2.5,dash=False):
    for i in range(1,len(xs)):
        line(xs[i-1],ys[i-1],xs[i],ys[i],col,width,dash)


def overview():
    factor=med(rows[3])/med(rows[0])
    head(1,"达标成本",f"从 2 到 5 比特，QDM 达标成本增至 {factor:.1f} 倍",
         "每个规模训练 24 组。两份独立评分都连续两档满足 T ≤ 0.10 时，记第二档达标。至少 12 组达标才读出中位成本。")
    txt(L,150,"让一半训练达标，要多少次测量？",18,ink,True)
    txt(R,150,"万次模拟读数   /   纵轴每格翻倍",14,muted,False,"right")
    xs=[xq(n) for n in ns]
    y=lambda v: 215+34*math.log2(cap/v)
    rect(xq(9),198,R-xq(9),238,soft)
    for k in range(7):
        v=cap/2**k
        line(113,y(v),R,y(v),orange if not k else rule,1,not k)
        txt(103,y(v)+4,f"{v/10000:,.1f}",12.5,orange if not k else muted,not k,"right")
    mid(252,186,"实测中位成本",14,green,True)
    line(161,181,188,181,green,2.8)
    dot(175,181,4.2,green)
    mid(709,182,"中位成本超过 3,355.4 万次，只知道下限",15,orange,True)
    for x,n,r in zip(xs,ns,rows):
        if med(r) is None:
            line(x,215,x,193,orange,2.4)
            for sgn in [-1,1]:
                line(x+sgn*6,201,x,193,orange,2.4)
        mid(x,453,n,14,ink,True)
    guide=[med(rows[0])*(n/2)**2 for n in ns]
    pathline(xs,[y(v) for v in guide],blue,1.9,True)
    pathline(xs[:4],[y(med(r)) for r in rows[:4]],green,3.4)
    for j,(x,r) in enumerate(zip(xs[:4],rows[:4])):
        ypos=y(med(r))
        dot(x,ypos,7,white)
        dot(x,ypos,5.2,green)
        mid(x-(10 if j<3 else 0),ypos-(19 if j in (0,2) else 13),f"{med(r)/10000:,.1f}",15,green,True)
    assert guide[6]==cap/4 and gate_stats(rows[0])["cumulative"][spec["budgets"].index(cap//16)-1]==24
    dot(xs[6],y(guide[6]),4.4,blue)
    line(xs[6],y(guide[6])+5,xs[6],310,blue,1)
    rect(490,310,429,104,white,5)
    rect(490,310,3,104,blue)
    txt(505,334,"蓝色虚线以 2 比特为起点，按比特数的平方增长。",14,blue,True)
    txt(505,357,"按此参照，8 比特约需 839 万次。",14,ink)
    txt(505,379,"实际给了 4 倍预算，仍无一组达标。",14,ink)
    txt(505,401,"浅色区为留出检验的 10、12 比特。",13,muted)
    txt(L,453,"比特数",13,muted)
    txt(L,486,"用完预算前，有多少组曾经达标？",18,ink,True)
    txt(R,486,"每组最多 33,554,432 次测量",14,muted,False,"right")
    base=597
    line(110,base,R,base)
    for x,r in zip(xs,rows):
        h=hits(r)
        high=base-h*3
        col=green if h>=12 else orange
        rect(x-23,high,46,max(2,h*3),col,2)
        mid(x,high-(21 if h==8 else 9),f"{h}/24",14,col,True)
    line(110,base-36,R,base-36,"#89A1AE",1,True)
    txt(102,base-32,"半数",13,muted,False,"right")
    for x,n in zip(xs,ns):
        mid(x,616,n,13,ink,True)
    txt(L,616,"比特数",13,muted)
    rect(L,634,R-L,43,mint,5)
    mid((L+R)/2,662,"6 比特只有 8 组达标。7、8、10、12 比特合计 96 组，无一连续达标。",16,green,True)


def theory():
    head(2,"理论对照","一轮的开销符合理论，达标所需的轮数也在增加",
         "理论约束每个位置更新的期望读数。一轮要更新 6n − 2 个位置，因此一轮的期望开销随比特数 n 线性增长。")
    txt(L,150,"独立首轮检查    /    每个位置平均用了多少次测量？",18,ink,True)
    txt(R,150,"24 组的均值",14,muted,False,"right")
    y=lambda v: 333-(v-640)*.17
    rect(112,y(1458),832,y(640)-y(1458),mint)
    for v in [640,1458]:
        line(112,y(v),R,y(v),"#72A798",1,True)
        txt(102,y(v)+5,f"{v:,}",14,green,True,"right")
    txt(119,216,"理论期望范围约为 640 至 1,458 次",14,green,True)
    xs=[xq(n) for n in ns]
    vals=[r["first_sweep"]/(6*n-2) for n,r in zip(ns,rows)]
    pathline(xs,list(map(y,vals)),green,2.8)
    for n,x,v in zip(ns,xs,vals):
        dot(x,y(v),4.5,green)
        mid(x,y(v)-12,f"{v:,.0f}",13,ink,True)
        mid(x,355,n,14,ink,True)
    txt(L,355,"比特数",13,muted)
    txt(L,395,"到半数达标的那一档，24 组平均已经训练了多少轮？",18,ink,True)
    cells=[]
    for n,r in zip(ns[:4],rows[:4]):
        cycle,cost=at_median(n,r)
        cells.append([n,6*n-2,f"{cycle:,.1f}",f"{cost:,.0f}",f"{med(r):,}",f"{med(r)/med(rows[0]):.2f} 倍"])
    table(411,["比特","位置数","平均轮数","平均每轮读数","中位达标读数","相对 2 比特"],
          [89,111,155,179,192,172],cells,rowh=29)
    txt(L,580,"平均轮数 = 该档全部训练的平均完整更新数 ÷ 位置数。平均每轮读数 = 该档预算 ÷ 平均轮数，含末批开销。",13.5,muted)
    txt(L,602,"上图来自独立首轮诊断。下表取训练开始至该档的累计值。6 比特起达标不足一半，不计算达标档的轮数。",13.5,muted)
    a,b=at_median(2,rows[0])
    d,e=at_median(5,rows[3])
    note(618,f"从 2 到 5 比特，每轮开销增至 {e/b:.2f} 倍，轮数增至 {d/a:.2f} 倍，两者相乘约为 {med(rows[3])/med(rows[0]):.1f} 倍。",
         "只看每轮读数会低估总成本。这一拆分说明训练进度也变慢了，具体原因还需测量更新方向和噪声。")


def curves():
    head(3,"固定预算","预算再翻倍，大尺寸的误差仍然偏高",
         "T 越小越好。曲线对每个尺寸的 24 组训练和两份面板取平均。单组能否达标，要逐档检查两份评分。")
    txt(L,150,"后半程的平均 T",18,ink,True)
    txt(R,150,"标记为正式预算档，每两档读数翻倍",14,muted,False,"right")
    xs=[111+i*72.8 for i in range(11)]
    y=lambda t:387-t*141
    for val in [0,.1,.5,1.,1.5]:
        line(111,y(val),864,y(val),orange if val==.1 else rule,1,val==.1)
        if val!=0:
            txt(100,y(val)+5,f"{val:.2f}",13,orange if val==.1 else muted,False,"right")
    for n,col,offset in [(12,blue,-11),(7,"#77569D",5),(6,orange,3),(5,green,5)]:
        values=rows[ns.index(n)]["qdm"]["T"][10:]
        pathline(xs,list(map(y,values)),col,2.5)
        for x,t in zip(xs,values):
            dot(x,y(t),3.2,col)
        txt(871,y(values[-1])+offset,f"{n} 比特",14,col,True)
    for i,x in enumerate(xs):
        if i%2==0:
            mid(x,410,f"{spec['budgets'][10+i]/1e4:,.1f}",13,muted)
    txt(R,410,"万次",13,muted,False,"right")
    txt(L,448,"放宽标准后，达标的组数有多少？",17,ink,True)
    txt(R,448,"每个尺寸共 24 组",14,muted,False,"right")
    cells=[[f"T ≤ {eps:.2f}"]+[gate_stats(r,eps=str(eps))["count"] for r in rows] for eps in [.1,.2,.3]]
    table(462,["比特数"]+ns,[142]+[84]*9,cells,rowh=29)
    txt(L,600,"第一行是主判据，其余两行只检验对门槛的敏感性。7 比特有 1 组末档两份 T 均 ≤ 0.10，但只通过了一档。",13.5,muted)
    note(618,"7 比特及以上，即便放宽到 T ≤ 0.30，也只有 1/96 组连续两档达标。",
         "12 比特从约 1,678 万次到 3,355 万次时，平均 T 从 0.653 降至 0.602。仍有进步，无法判断增大预算后会在哪里达标。")


def comparison():
    head(4,"配对比较","相同预算下，小尺寸的 QDM 更接近目标",
         "每位教师对应一对同初值的 QDM 和小批 OT。末档为 33,554,432 次。深绿色粗体标出两法中更小的末档平均 T。")
    cells=[]
    emph=[]
    for n,r,ini in zip(ns,rows,initial):
        q,o=[r[k]["T"][-1] for k in ("qdm","ot")]
        lo,hi=r["gap95"][-1]
        cells.append([n,f"{ini:.3f}",f"{q:.4f}",f"{o:.4f}",f"{r['gap'][-1]:+.4f}",
                      f"[{lo:+.4f}, {hi:+.4f}]",f"{r['qdm']['R'][-1]:.3f}",f"{r['ot']['R'][-1]:.3f}"])
        emph.append([i for i,x in enumerate((q,o),2) if x==min(q,o)])
    table(136,["比特","初始 T","QDM T","OT T","差值","差值的 95% 区间","QDM R","OT R"],
          [68,91,111,107,100,213,109,99],cells,emph,rowh=27,fsize=13.5)
    txt(L,429,"差值取 QDM 减 OT。按教师配对重抽 400 次，给出描述区间。7 比特的区间跨过零。8、10、12 比特的 OT 误差较低。",13.5,muted,limit=898)
    txt(L,452,"T 用同尺寸典型错配作单位，R 用两组内部相似度之和作分母。两者都由模拟器独立评分。R 只作诊断。",13.5,muted)
    txt(L,486,"主判据下，QDM 累计 99/216 组达标，小批 OT 为 0/216 组",17,ink,True)
    arr=[["QDM 达标率下限"],["QDM 达标率上限"],["末档仍通过"]]
    for r in rows:
        g=gate_stats(r)
        for j,val in enumerate(g["intervals"][-1]):
            arr[j].append(f"{100*val:.1f}%")
        arr[2].append(f"{g['retained']}/{g['count']}" if g["count"] else "无")
    table(498,["比特数"]+ns,[160]+[82]*9,arr,rowh=25,fsize=13)
    txt(L,619,"上下限为 Wilson 95% 区间。OT 每个尺寸均为 0 至 13.8%。末档仍通过以曾达标为分母，共 93/99 组。",13.5,muted)
    txt(L,649,"控制检查    /    两份面板都通过单档门槛的正确复本为 216/216，随机初值与完全错配均为 0/216。",15,green,True)
    txt(L,672,"每份面板各抽 128 个目标和 128 个学生样本。T ≤ 0.10 表示相对分布差异较小，不能换算成 10% 的物理误差。",13.5,muted)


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
    head(6,"外推与资源","留出尺寸都没达标，幂律和指数仍分不清",
         "用 2 至 8 比特的全部路径拟合，在训练 10、12 比特前写下预测。三种模型都预测这两档的中位成本超过上限。")
    txt(L,150,"预测一组训练用尽预算仍未达标的概率",18,ink,True)
    cells=[]
    for k,name in [("linear","仿射"),("power","幂律"),("exp","指数")]:
        model=lock["models"][k]
        values=[p[-1] for p in model["probabilities"]]
        cells.append([name]+[f"{v:.2%}" if v<.99995 else ">99.99%" for v in values]+[">3,355.4 万次",">3,355.4 万次"])
    cells.append(["实际观察","24/24","24/24",">3,355.4 万次",">3,355.4 万次"])
    table(165,["模型","10 比特未达标","12 比特未达标","10 比特中位成本","12 比特中位成本"],
          [108,182,182,213,213],cells,rowh=26)
    txt(L,320,"原假说要求幂指数在 0.75 至 2 之间、留出中位数误差各不超过一档，并且幂律的留出预测优于指数。",14,muted)
    txt(L,344,"放开指数范围拟合的幂律比预期更陡。它和指数模型都预测留出组几乎全部未达标，难以据此区分两者。",14,muted,limit=896)
    txt(L,368,"5 个尺寸的中位数不可见，触发预登记的证据不足判据。未达标轨迹按右删失处理，保留超过预算上限的概率。",14,muted)
    txt(L,402,"有限副本模拟    /    两种训练各自总读数相同",18,ink,True)
    cells=[]
    for k,name in [("qdm","QDM"),("ot","OT"),("diag","首轮诊断")]:
        bs=[s["diagnostic"]] if k=="diag" else [r[k]["bill"] for r in rows]
        vals=[sum(b[key] for b in bs) for key in ("teacher","student","inverse","rejected")]
        assert vals[0]+vals[1]==vals[2]
        cx=sum(b[key] for key in ("teacher_cx","student_cx","bell_cx") for b in bs)
        cells.append([name]+[f"{v:,}" for v in vals]+[max(b["max_replay"] for b in bs),f"{cx:,}"])
    table(417,["用途","教师正向","学生正向","总读数与逆执行","拒绝次数","重放峰值","逻辑 CX 总数"],
          [90,143,136,145,136,84,164],cells,rowh=27,fsize=13)
    txt(L,549,f"训练合计 {s['training']['inverse']:,} 次。精确模拟评分另计 {s['score_events']:,} 个输入事件。没有硬件实测。先导与短测单列。",13.5,muted)
    txt(L,574,"两个方法采用逐位置 Adam。QDM 学习率 0.03、批量 8、泊松率 2。小批 OT 学习率 0.15、批量 4。每事件最多重放 128 次。",13.5,muted,limit=898)
    txt(L,598,"两层 Ising 教师与共享 A4 学生，配对初值与查询随机流。21 档从 32,768 到 33,554,432。记录 432 条完整轨迹。",13.5,muted)
    note(616,"按预登记规则，固定 T 的总成本增长规律证据不足。结论限于当前任务族、学习器与预算。",
         f"来源为 NATIVE-026 封存卡及签名目录 {RUN.name} 下的 summary.json、prediction-lock.json 与逐条收据。")


def export(name,functions,bar):
    global c
    c=Canvas(str(OUT/(name+".pdf")),pagesize=(W,H),invariant=True)
    c.setTitle("QDM 达标成本与校准误差 T · NATIVE-026")
    c.setAuthor("NativeDrifting")
    for f in functions:
        f()
        c.showPage()
        bar.advance()
    c.save()


def build():
    global initial
    initial=cross_check()
    with Progress("Build report",12) as bar:
        export("results",[overview,theory,curves,comparison,circuit,ledger],bar)
        export("circuit",[circuit],bar)
        pages=[p.extract_text() for p in PdfReader(OUT/"results.pdf").pages]
        assert len(pages)==6 and pages[4]==PdfReader(OUT/"circuit.pdf").pages[0].extract_text()
        for n,r in zip(ns,rows):
            assert f"{hits(r)}/24" in pages[0]
            if med(r):
                assert f"{med(r)/10000:,.1f}" in pages[0] and f"{med(r):,}" in pages[1]
            assert f"{r['first_sweep']/(6*n-2):,.0f}" in pages[1]
            for k in ("qdm","ot"):
                assert f"{r[k]['T'][-1]:.4f}" in pages[3]
        assert f"{s['training']['inverse']:,}" in pages[-1] and "证据不足" in pages[-1]
        bar.advance()
        for p,name in [(1,"scaling"),(2,"theory"),(3,"curves"),(5,"circuit")]:
            subprocess.run(["pdftoppm","-png","-scale-to","1980","-f",str(p),"-l",str(p),
                            "-singlefile","results.pdf",name],check=True,cwd=OUT)
            bar.advance()
    print("Verified 432 trajectories, 9,072 checkpoints, 6 report pages and circuit.")


if __name__=="__main__":
    build()
