"""Run after strong_ot.py verify. ReportLab, pypdf, Poppler and Windows YaHei."""
from pathlib import Path
import csv
import json
import os
import hashlib
import subprocess
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from pypdf import PdfReader

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
RUN = ROOT/"runs/NATIVE-037/2db81d735f0518fd"
def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def records(name):
    with (RUN/name).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

summary = load(RUN/"summary.json")
initial = load(ROOT/"results/NATIVE-024/initial.json")
manifest = load(RUN/"manifest.json")
assert summary["signature"].startswith(RUN.name) and initial["signature"]==manifest["history"]
assert summary["split"]=="development" and summary["challenger"]=="sink"
assert not summary["holds_against_all"] and summary["main"]["decision"]=="unresolved"
for name, sha in manifest["files"].items():
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==sha
raw = {(r["section"],int(r["cap"]),r["group"],r["method"]):r for r in records("comparison.csv")}
resources = {(r["method"],r["cap"]):r for r in records("resources.csv") if r["stage"]=="eval"}
assert len(raw)==1596 and len(resources)==36
main = 262144
names = dict(qdm="QDM",dot="修正 OT",sink="Sinkhorn",sinkcov="Sinkhorn + 覆盖",ot="普通 OT",cov="OT + 覆盖")
tasks = dict(zip(initial["initial"],["固定 Ising 2","固定 Ising 3","连续 Ising 2","连续 Ising 4","交换演化 4","交换演化 6","混合 XX/ZZ 2","相关 Pauli 2","相关 Pauli 4","连续相位 1"]))
tasks = {k:tasks[k] for k in ("bank-2q","bank-3q","pauli-2q","pauli-4q","phase-1q","control-2q","control-4q","mixed-2q","exchange-4q","exchange-6q")}

def val(m,sec="total",cap=main,group="suite",field="score"):
    return float(raw[sec,cap,group,m][field])

def bill(m,field,cap=main):
    r = resources[m,str(cap)]
    return int(r[field])/int(r["paths"])

def best(v,offset=0,high=False):
    return {offset+i for i,x in enumerate(v) if x==(max(v) if high else min(v))}

def f(x):
    return f"{x:.4f}"

def leaders(rows,hi=()):
    selected = [set() for _ in rows]
    for i,col in enumerate(zip(*rows)):
        for j in best(col,high=i in hi):
            selected[j].add(i+1)
    return selected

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
    txt(R,30,f"NATIVE-037     /     {category}     /     {i:02d}",12,muted,True,"right")
    line(L,42,R,42)
    txt(L,81,title,28,ink,True,limit=R-L)
    txt(L,111,subtitle,16,muted,limit=R-L)
    line(L,692,R,692)
    txt(L,715,"有限副本模拟     /     共享线路 A     /     精确矩阵评分",12,muted)
    txt(R,715,f"开发实验    ·    {RUN.name}",12,muted,False,"right")

def note(y,title,body):
    rect(L,y,R-L,64,soft,5)
    rect(L,y,4,64,green)
    txt(L+16,y+24,title,15,ink,True,limit=R-L-32)
    txt(L+16,y+48,body,14,muted,limit=R-L-32)

def table(top, labels, widths, cells, emph=None, rowh=30, fsize=14):
    assert sum(widths)<=R-L, sum(widths)
    for i, items in enumerate([labels]+cells):
        y = top+i*rowh
        rect(L,y,sum(widths),rowh,ink if i==0 else (soft if i%2==0 else white))
        px=L
        for j, (val, w) in enumerate(zip(items,widths,strict=True)):
            selected = i>0 and emph and j in emph[i-1]
            mid(px+w/2,y+rowh/2+fsize*.35,val, fsize if i else fsize-.5,
                white if i==0 else green if selected else ink, bool(i==0 or selected), w-8)
            px += w
    line(L,top+(len(cells)+1)*rowh,L+sum(widths),top+(len(cells)+1)*rowh)


def title(y,t,right=""):
    txt(L,y,t,18,ink,True)
    if right:
        txt(R,y,right,13,muted,False,"right")


def overview():
    head(1,"实验结论","QDM 的分布误差最低，逐个匹配时排第五",
         "同一批训练结果用两种办法评分，领先方法发生变化。主预算为每条训练轨迹 262,144 次测量。")
    title(150,"六种方法的平均表现","六类任务等权  /  绿色粗体是该列最佳均值")
    data = [[val(m),val(m,"match"),val(m,"coverage99"),val(m,cap=524288),val(m,"match",524288)] for m in names]
    assert best([x[0] for x in data])=={0} and best([x[1] for x in data])=={5}
    assert sum(d[1]<data[0][1] for d in data)==4
    cells = [[names[m],f(a),f(b),f"{cov:.2%}",f(d),f(e)] for m,(a,b,cov,d,e) in zip(names,data)]
    table(168,["方法","26 万  分布 ↓","26 万  匹配 ↓","26 万  覆盖 ↑","52 万  分布 ↓","52 万  匹配 ↓"],
          [186,142,142,144,142,142],cells,leaders(data,[2]),33)
    txt(L,422,"分布误差 S 同时看生成样本与目标的距离，以及两边各自有多分散。匹配误差看 256 对样本一一配好后平均差多少。",14,muted,limit=R-L)
    txt(L,445,"覆盖率是目标中至少能找到一个重叠超过 0.99 的生成样本的比例。两种误差的计算方式不同，请在同一列内比较。",14,muted,limit=R-L)
    title(485,"QDM 是否保住了优势？","主对手由独立调参教师预先选出")
    note(502,"比预选的 Sinkhorn 平均低 7.26%，优势大小仍有不确定性。",
         "误差少了 0.01986，配对差的 95% 区间为 0.01382 到 0.02591。预设要求区间下限高于 0.02，这次没有达到。")
    note(583,"与两种加覆盖项的方法相比，QDM 的分布误差优势达到了预设门槛。",
         "按对方的一一匹配评分，OT + 覆盖在两档都排第一。26 万次时，Sinkhorn 在十个任务上的匹配误差都低于 QDM。")
    txt(L,676,"历史开发集  /  80 位教师  /  10 个任务  /  2 个训练种子  /  2 档容量  /  每种方法 320 条轨迹",13,muted)

def details():
    head(2,"逐项结果","六类任务里，QDM 有四类平均排第一",
         "主预算下，固定线路库由 Sinkhorn 加覆盖项领先，混合分布由修正 OT 略微领先。下表按具体任务拆开。")
    title(151,"分布误差 S，越低越好","任务名末尾的数字为比特数  /  初始值不参与排名")
    rows,mark=[],[]
    for task,label in tasks.items():
        v=[val(m,group=task) for m in names]
        rows.append([label,f(initial["initial"][task])]+list(map(f,v)))
        mark.append(best(v,2))
    assert sum(2 in b for b in mark)==3
    table(166,["任务","初始","QDM","修正 OT","Sinkhorn","Sinkhorn + 覆盖","普通 OT","OT + 覆盖"],
          [146,90,96,101,110,139,101,115],rows,mark,28,13.5)
    title(515,"只比较 QDM 和 Sinkhorn","同一批模型，两种评分")
    for i,(s,t) in enumerate([("total","分布误差"),("match","匹配误差")]):
        n=sum(val("qdm",s,group=k)<val("sink",s,group=k) for k in tasks)
        y=548+43*i
        txt(L,y,t,15,ink,True)
        x=157
        if n:
            rect(x,y-21,58*n,29,green,2)
            mid(x+29*n,y-1,f"QDM   {n} 项",13,white,True)
        rect(x+58*n,y-21,58*(10-n),29,blue,2)
        mid(x+58*n+29*(10-n),y-1,f"Sinkhorn   {10-n} 项",13,white,True)
        txt(R,y,f"QDM 领先 {n} / 10",14,muted,True,"right")
    note(617,"单项获胜次数和总平均回答的问题不同。",
         "六种方法一起比，QDM 在十项中拿到三项第一。分组平均还计入各项差多少，并让每一类任务权重相同。")

def budgets():
    head(3,"预算与代价","五档预算下，QDM 的平均分布误差都最低",
         "五档记录来自同一批训练轨迹。每档给定教师与学生合计测量上限，统计该上限内最后一次完整更新。")
    title(145,"平均分布误差 S","共同初始值  "+f(initial["suite"]))
    rows,mark=[],[]
    for cap in (65536,131072,196608,262144,524288):
        v=[val(m,cap=cap) for m in names]
        assert best(v)=={0}
        rows.append([f"{cap:,}"]+list(map(f,v)))
        mark.append(best(v,1))
    table(160,["总读数","QDM","修正 OT","Sinkhorn","Sinkhorn + 覆盖","普通 OT","OT + 覆盖"],
          [124,120,120,120,164,120,130],rows,mark,28)
    title(365,"主预算下，每条轨迹平均花了多少资源","末列另把教师调用上限固定为 65,536 次")
    cells=[]
    for m,name in names.items():
        v=[bill(m,k) for k in ("teacher","student","teacher_handles","updates")]
        cells.append([name]+[f"{a:,.0f}" for a in v]+[str(resources[m,str(main)]["peak"]),f(val(m,"teacher",65536))])
    table(381,["方法","教师调用","学生调用","教师事件","更新次数","单事件峰值","等教师预算 S ↓"],
          [174,122,122,115,110,111,144],cells,[{6} if i==0 else set() for i in range(6)],28,13.5)
    txt(L,602,"QDM 平均调用教师约 13.6 万次，少于 Sinkhorn 的 15.2 万次，但要打开更多不同的教师事件。",14,ink,True,limit=R-L)
    txt(L,627,"每次读数都含一次学生逆线路，表中学生调用只统计正向。教师重放数等于教师调用减去实际使用的不同事件数。",13.5,muted,limit=R-L)
    txt(L,651,"教师事件表示一次抽取，抽到的线路可以相同。QDM 使用更多独立抽取，若获取新事件很贵，不能仅看总读数。",13.5,muted,limit=R-L)
    txt(L,675,"相同教师调用上限下各法总读数不同。表内结果未比较达到同一精度所需的成本。",13.5,muted)

def circuit():
    head(4,"测量与部署","训练与部署共用同一套学生线路",
         "训练用有限次测量模拟。下图画一对系统与参考比特，实际对 n 对并行操作。精确矩阵仅用于设备内部和留出评分。")
    def wire(y):
        line(125,y,922,y,muted,1.4)
    def gate(x,y,t,w=64,col=blue):
        rect(x-w/2,y-17,w,34,col,4)
        mid(x,y+5,t,14,white,True,w-8)
    def cx(x,y,z):
        line(x,y,x,z,blue,1.6)
        dot(x,y,4,blue)
        dot(x,z,9,blue)
        dot(x,z,7,white)
        line(x-7,z,x+7,z,blue,1.4)
        line(x,z-7,x,z+7,blue,1.4)
    title(150,"A    重叠测量","一次源正向、一次学生逆、每对两次 CX")
    for y,t in ((193,"系统 |0>"),(244,"参考 |0>")):
        wire(y)
        txt(L,y+5,t,14,muted)
    gate(176,193,"H",38)
    cx(236,193,244)
    gate(359,193,"教师或冻结学生",162,green)
    gate(546,193,"查询逆 U†",125)
    cx(658,193,244)
    gate(726,193,"H",38)
    for y in (193,244):
        gate(847,y,"测 Z 基",92)
    txt(L,286,"全局读出看所有位是否为零。QDM 分别从教师和冻结学生取样，按泊松均值 2 做重复检验，全通过才收下。",14,muted)
    txt(L,311,"固定同一事件，正负移位各测 4 次。两侧各取 32 个通过事件，每个查询累加 (正计数 - 负计数) / 16，教师侧减学生侧。",14,muted)

    title(358,"B    三个新增对照","每步 8 个教师事件，中心与正负移位每格各 4 次")
    txt(L,390,"普通 OT 加覆盖项时，每个教师样本还会寻找与它最相近的生成样本。覆盖权重为 0.5，重叠下限为 0.05。",14,muted,limit=R-L)
    txt(L,418,"Sinkhorn 用软匹配并扣除学生自项。按交接包保留 30 次迭代，正则系数 0.1，求导计入匹配计划的变化。",14,muted,limit=R-L)
    txt(L,446,"每法按任务与容量独立选学习率 0.03 或 0.15，固定或后期降至四分之一。调参教师和评估教师分开。",14,muted,limit=R-L)
    txt(L,474,"两份独立留出面板各 1,024 个事件，四比特连续 Ising 各 512 个。匹配和覆盖只取各面板前 256 个。",14,muted,limit=R-L)
    title(502,"C    训练后部署","重新使用同一潜变量，即可在不同输入上重放同一幺正")
    wire(551)
    wire(599)
    txt(L,556,"输入 i",14,muted)
    txt(L,604,"相邻位",14,muted)
    for y in (551,599):
        gate(209,y,"RX")
        gate(326,y,"RZ")
    cx(445,551,599)
    gate(541,599,"RZ",64,green)
    cx(638,551,599)
    rect(737,533,155,83,soft,6)
    mid(815,568,"相同门序再做一层",15,ink,True)
    mid(815,594,"用第二层的角度",13,muted)
    txt(L,651,"每次抽三维均匀随机数，K 项余弦特征乘共享权重生成角度。每层在每条相邻边上用 CX、RZ、CX 实现 RZZ。",14,muted)
    txt(L,674,"部署共 K(6n - 2) 个可训练参数，4(n - 1) 个 CX。训练用有限读数模拟，设备真值只供内部采样和单独评分。",13,muted)




def export(filename, pages):
    global c
    dest=OUT/(filename+".pdf")
    c=Canvas(str(dest),pagesize=(W,H),invariant=1)
    c.setTitle("QDM 与 OT 强基线 | NATIVE-037")
    for draw in pages:
        draw()
        c.showPage()
    c.save()
    reader=PdfReader(str(dest))
    assert len(reader.pages)==len(pages)
    texts=[p.extract_text() for p in reader.pages]
    assert all("NATIVE-037" in p for p in texts)
    if filename=="results":
        for m in names:
            for sec in ("total","match"):
                assert f(val(m,sec)) in texts[0]
            for key in tasks:
                assert f(val(m,group=key)) in texts[1]
    subprocess.run(["pdftoppm","-f","1","-l","1","-singlefile","-scale-to","1750","-png",
                    str(dest),str(OUT/("scores" if filename=="results" else filename))],check=True)

if __name__=="__main__":
    export("results",[overview,details,budgets,circuit])
    export("circuit",[circuit])
    print("Verified 4 report pages and the circuit.")
