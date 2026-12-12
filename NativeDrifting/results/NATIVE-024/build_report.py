"""Regenerate after fair_baselines.py verify and initial.py. Requires ReportLab, pypdf and Poppler."""
from pathlib import Path
import csv
import hashlib
import json
import os
import subprocess

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from pypdf import PdfReader

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
RUN = ROOT/"runs/NATIVE-024/e0fb1eb7a2b00a48"
def read(name):
    return json.loads((RUN/name).read_text(encoding="utf-8"))
def data(name):
    with (RUN/name).open(encoding="utf-8-sig",newline="") as src:
        return list(csv.DictReader(src))

s,lock,manifest = map(read,["summary.json","lock.json","manifest.json"])
spec = json.loads((ROOT/"research/protocols/NATIVE-024.json").read_text(encoding="utf8"))
init = json.loads((OUT/"initial.json").read_text(encoding="utf8"))
assert s["signature"] == init["signature"] and s["signature"].startswith(RUN.name)
assert manifest["split"]=="development" and s["teacher_covered"] and s["decision"]=="unresolved"
assert lock["challenger"]=="exp" and s["primary"]["method"]=="exp"
assert sum(s["paths"].values())==5440
for f,h in manifest["files"].items():
    assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h, f
raw = {(r["section"],int(r["cap"]),r["group"],r["method"]):r for r in data("comparison.csv")}
res = {(r["method"],r["cap"]):r for r in data("resources.csv") if r["stage"]=="eval"}
extras = data("shadows.csv")
tasks = [r["task"] for r in extras]
labels = ["固定 Ising 2","固定 Ising 3","相关 Pauli 2","相关 Pauli 4","连续相位 1",
          "连续 Ising 2","连续 Ising 4","混合 XX/ZZ 2","交换演化 4","交换演化 6"]
names = {"qdm":"QDM","exp":"指数核 MMD","m2":"二阶 MMD","dot":"修正 OT",
         "energy":"能量核 MMD","ot":"普通 OT","shadow":"影子生成器"}
main = spec["primary"]
caps = spec["caps"]
def get(m,cap=main,group="suite",part="total",field="score"):
    return float(raw[part,cap,group,m][field])

methods = sorted(names,key=get)
assert methods[0:2]==["exp","qdm"]
def leaders(vals,offset=0):
    return {k+offset for k,v in enumerate(vals) if v==min(vals)}
def bill(m,key,cap=main):
    r=res[m,str(cap)]
    return int(r[key])/int(r["paths"])
def ci(m,cap=main,group="suite",part="total"):
    d,l,u = [get(m,cap,group,part,key) for key in ("delta","lower","upper")]
    return [f"{d:+.5f}",f"[{l:+.5f}, {u:+.5f}]"]
def wins(m,cap):
    return sum(get(m,cap,k)==min(get(a,cap,k) for a in methods) for k in tasks)
def fmt(x):
    return f"{x:.4f}"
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
    txt(R,30,f"NATIVE-024     /     {category}     /     {i:02d}",12,muted,True,"right")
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
    head(1,"结果总表","QDM 和指数核 MMD 的误差最小，胜负未定",
         "同样的共享线路、初值和调参机会，七种方法学习同一批随机量子过程。误差 S 越小越好。")
    title(153,"不同总测量次数下的平均生成误差","绿色粗体为每列最低值，末列统计主档十项任务")
    cells,emph = [],[]
    for m in methods:
        cells.append([names[m]]+[fmt(get(m,b)) for b in caps]+[f"{wins(m,main)}/10"])
        emph.append({1+i for i,b in enumerate(caps) if get(m,b)==min(get(x,b) for x in methods)})
    table(171,["方法"]+[f"{b:,}" for b in caps]+["主档第一"],[168]+[122]*5+[120],cells,emph,34,15)
    txt(L,468,"主档为 262,144 次。每格按教师配对，先平均训练种子和容量，再在每类内平均尺寸，最后让六类任务权重相同。",14,muted)
    title(509,"事先选定的对手是指数核 MMD","误差差值 = QDM 减指数核 MMD")
    d,interval=ci("exp")
    txt(L,542,f"主档差值为 {d}，配对 95% 描述区间为 {interval}。六类任务中，双方各有三类误差更低。",15,ink,True)
    txt(L,571,"预设胜出条件要求整个区间越过 0.02 的实用差距，且至少四类领先。本次两方均未达到，也没有做正式等效检验。",14,muted)
    note(609,"生成质量提升很大，但证据还无法说明 QDM 的额外筛选步骤值得付出。 ",
         f"相同线路训练前的平均误差为 {fmt(init['suite'])}。主档指数核 MMD 为 {fmt(get('exp'))}，QDM 为 {fmt(get('qdm'))}。后者平均少完成约 {bill('exp','updates')-bill('qdm','updates'):.0f} 次更新。")


def by_task():
    head(2,"任务明细","QDM 在连续相位和四比特连续 Ising 上排名第一",
         "主档总测量 262,144 次。每行 8 位教师，每位教师有两个训练种子、两档容量。名称后的数字是比特数。")
    cells,emph=[],[]
    for task,label in zip(tasks,labels):
        v=[get(m,main,task) for m in methods]
        cells.append([label,fmt(init["initial"][task])]+list(map(fmt,v)))
        emph.append(leaders(v,2))
    table(137,["任务","初始","指数核","QDM","二阶核","修正 OT","能量核","普通 OT","影子"],
          [138,88]+[96]*7,cells,emph,29,13.5)
    txt(L,480,"初始列为事后按原种子和留出面板重建的未训练线路，不参加排名。每行比较七种通用方法，按未舍入值加粗。",14,muted)
    title(518,"容量改变时，两种领先方法的顺序也会改变")
    cells,emph=[],[]
    for k in ("K4","K8"):
        v=[get(m,main,k) for m in methods]
        cells.append([k]+list(map(fmt,v)))
        emph.append(leaders(v,1))
    table(535,["容量","指数核","QDM","二阶核","修正 OT","能量核","普通 OT","影子"],[114]+[112]*7,cells,emph,27)
    txt(L,651,"六比特交换演化的两法均值差为 +0.05768，但区间覆盖零。相关 Pauli 两个尺寸均由指数核 MMD 排名第一。",14,muted)
    txt(L,674,"分任务第一表示该行平均值最低。分项区间未校正多重比较，不能把名次直接解释成确定优势。",14,muted)


def compare():
    head(3,"测量开销","同样的总测量次数，能更新多少次参数？",
         "主档每种方法共 320 条配对轨迹。除最高重放外，资源取每条轨迹的算术平均。教师指要学习的目标过程。")
    cells=[]
    for m in methods:
        r=res[m,str(main)]
        cells.append([names[m]]+[f"{bill(m,k):,.0f}" for k in ("teacher","student","inverse","teacher_handles","rejected","updates")]+[r["peak"]])
    table(138,["方法","教师正向","学生正向","查询逆","教师事件","拒绝","更新","重放峰值"],
          [143,118,114,116,109,103,88,107],cells,rowh=28,fsize=13.5)
    txt(L,387,"总测量 = 教师正向 + 学生正向。查询逆另记。QDM 遇到筛选失败会补抽，指数核 MMD 让失败项贡献零，继续下一批。",14,muted)
    title(426,"如果教师调用最多只有 65,536 次","取上限内最后完整更新，七法全部覆盖")
    cells,emph=[],[]
    for m in sorted(methods,key=lambda x:get(x,65536,part="teacher")):
        cells.append([names[m],fmt(get(m,65536,part="teacher")),f"{bill(m,'total','teacher'):,.0f}",
                      f"{bill(m,'updates','teacher'):,.0f}"])
        emph.append({1} if m=="exp" else set())
    table(443,["方法","生成误差 S","总测量","更新"],[158,133,134,95],cells,emph,27,13)
    rect(589,443,355,216,soft,5)
    txt(605,474,"两种预算回答的问题不同",16,ink,True)
    for i,line1 in enumerate(["教师调用受限时，指数核 MMD 的误差更低，",
                              "但它平均使用了约 13.81 万次总测量，",
                              "QDM 约 12.41 万次，相差约 1.40 万次。",
                              "QDM 减指数核 MMD 的差为 +0.01411，",
                              "配对 95% 区间为 [+0.00572, +0.02250]。",
                              "这个辅助比较不能替代总测量主判据。"]):
        txt(605,506+i*25,line1,13.5,muted,limit=322)

def secondaries():
    head(4,"辅助对照","旧 OT 同时改两处，误差才降下来",
         "从相同的 320 条旧 OT 轨迹出发。在 262,144 次测量后改变训练规则，继续到 524,288 次。")
    configs = [("原样继续","old_ot"),("学习率降到原来的 1/4","ot_slow"),
               ("加入学生自匹配修正","dot_fixed"),("同时做两项修改","dot_slow")]
    high=caps[-1]
    v=[get(k,high,part="fork") for _,k in configs]
    rows=[[name,fmt(score)]+(ci(k,high,part="fork") if i else ["参照","参照"]) for i,((name,k),score) in enumerate(zip(configs,v))]
    table(139,["后半程做法","生成误差","原样减该方案","差值的 95% 描述区间"],[288,148,178,284],rows,
          [{1} if x==min(v) else set() for x in v],32,15)
    txt(L,329,f"两项一起改，比原样继续少了 {(1-min(v)/v[0])*100:.1f}% 的误差。只改一项都变差。这批结果不能归功于某一项单独奏效。",15,ink,True)
    txt(L,355,"修正项会额外比较两批学生样本。这里沿用旧配置，从训练中途开始改。主表的修正 OT 从第一步起使用新规则。",14,muted)
    title(403,"影子测量能把局部统计量估得很准，但生成器仍会丢失信息","主档同一批影子数据")
    def avg(field):
        weights=[.5,.5,.5,.5,1,.5,.5,1,.5,.5]
        return sum(w*float(r[field]) for w,r in zip(weights,extras))/6
    local=[[avg(prefix+str(i)) for i in (1,2)] for prefix in ("direct_rmse","generator_rmse")]
    table(422,["交付方式","局部一阶 RMSE","局部二阶 RMSE"],[336,281,281],
          [[k]+list(map(fmt,row)) for k,row in zip(["直接从影子估计","用拟合后的共享线路生成"],local)],
          [{j+1 for j in range(2) if row[j]==min(x[j] for x in local)} for row in local],31,14)
    txt(L,545,"这里比较的是局部统计量的均方根误差，不能与生成误差 S 比数值大小。七法主表要求能输出可重放、可执行的线路。",14,muted)
    phase,mix=extras[4],extras[7]
    note(581,"已知物理规律时，两个专用拟合对照远比通用线路准。",
         f"复用每条影子数据的 {float(phase['teacher_mean']):,.0f} 次有效教师调用，连续相位 S 为 {float(phase['physical_S']):.6f}，XX/ZZ 为 {float(mix['physical_S']):.6f}。已知族形式，单独列示。")
    txt(L,672,"相位和 XX/ZZ 专用生成器每次分别用 0 和 2 个 CX。其余八项没有对应物理拟合结果。",13,muted)


def circuit():
    head(5,"测量线路","同一个学生生成器，训练时有两种读出方式",
         "上图以一对系统与参考比特示意 Bell 测试。实际对 n 对并行制备，源与查询逆分别作用在全部系统比特。")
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
    title(358,"B    过程影子","每个位置的九种输入轴与输出轴组合各测一次")
    wire(402)
    txt(L,407,"系统 |0>",14,muted)
    gate(234,402,"制备随机正负本征态",189)
    gate(469,402,"教师或学生正向",155,green)
    gate(680,402,"测 X、Y 或 Z",131)
    gate(859,402,"保留 n 位",116)
    txt(L,450,"回乘输入符号。同一教师事件做两遍独立测量，估计均值和二阶矩。学生另取两遍估残差，原位及正负移位各一遍估导数。",14,muted)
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


def protocol():
    head(6,"协议与核验","总共核验 5,440 条路径，按 80 位教师比较",
         "调参用另一组 40 位开发教师。评估复用 NATIVE-020 的教师和留出面板，结果只适用于这轮开发比较。")
    title(145,"主档误差差值与资源","差值为 QDM 减该方法，负数代表 QDM 误差更小")
    rows=[]
    for m in methods:
        rows.append([names[m]]+(ci(m) if m!="qdm" else ["参照","参照"])+
                   [f"{bill(m,k):,.0f}" for k in ("student_cx","bell_cx","uncommitted")])
    table(163,["方法","差值","95% 描述区间","学生 CX","Bell CX","未更新读数"],
          [156,105,227,148,130,132],rows,rowh=26,fsize=13)
    txt(L,394,"资源为每条轨迹均值。学生 CX 含正向及逆调用，交换演化的教师 CX 未知。最后未完成的一步也计费。",13,muted)
    title(432,"从调参到判断")
    lines=[
      "七法各试四个 Adam 日程。学习率 0.03 或 0.15，保持固定或在 65,536 次后乘 0.25。每个任务和容量按调参均值选择。",
      "初值与潜变量流配对，批量 8，教师匿名正向，每事件最多 128 次。OT 用有限读数匹配。指数核、二阶核和八阶能量核均含学生项。",
      "能量误差 S 用两倍师生距离减去教师、学生各自的内部距离，再除以教师离散度。距离为过程不保真度的平方根，内部去对角。",
      "两套面板各有 1,024 个事件，四比特连续 Ising 各 512 个。精确矩阵评分不占训练预算。主比较按教师配对，分格加权，自由度 7。",
      "调参 2,240 条、配对 2,240 条、旧 OT 续跑 960 条。核对旧收据 8,320 份。全员到达规定档位，不按分数选停。",
      f"扣除旧前缀 {s['prefix_reuse']:,} 次后，协议账单新增 {s['new_reads']:,} 次模拟读数。另有 {s['scoring_student_events']:,} 个学生评分事件。",
      f"物理拟合另评 {s['physical_scoring_events']:,} 个事件。事后初值另评 {init['scoring_student_events']:,} 个事件。均未进入训练或选参。",
      "数据源为同签名目录的 comparison.csv、resources.csv、shadows.csv、lock.json 及 summary.json。初值见归档的 initial.json。"]
    for i,t in enumerate(lines):
        txt(L,461+i*29,t,13.8,muted,limit=R-L)


def export(name,pages):
    global c
    c=Canvas(str(OUT/(name+".pdf")),pagesize=(W,H),invariant=True)
    c.setTitle("随机幺正生成的七种方法 · NATIVE-024")
    for fn in pages:
        fn()
        c.showPage()
    c.save()


if __name__=="__main__":
    export("results",[overview,by_task,compare,secondaries,circuit,protocol])
    export("circuit",[circuit])
    pages=[p.extract_text() for p in PdfReader(OUT/"results.pdf").pages]
    assert len(pages)==6
    for m in methods:
        assert all(fmt(get(m,b)) in pages[0] for b in caps)
        assert all(fmt(get(m,main,k)) in pages[1] for k in tasks)
        assert fmt(get(m,65536,part="teacher")) in pages[2]
    assert all(fmt(get(k,caps[-1],part="fork")) in pages[3] for k in spec["forks"])
    assert f"{s['new_reads']:,}" in pages[-1] and ci("exp")[0] in pages[0]
    for source,page,name in [("results",1,"scores"),("circuit",1,"circuit")]:
        subprocess.run(["pdftoppm","-png","-scale-to","1980","-f",str(page),"-l",str(page),
                        "-singlefile",source+".pdf",name],check=True,cwd=OUT)
    print("Six pages, scores, circuits and resources checked.")
