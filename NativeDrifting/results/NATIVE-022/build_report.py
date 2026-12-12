"""Create the vector circuit plates and the NATIVE-022 report from the verified comparison."""
import json
import math
import os
from pathlib import Path
import subprocess

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from pypdf import PdfReader

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
RUN = ROOT/"runs/NATIVE-022/060bb7c9a2f22816"
data = json.loads((RUN/"comparison.json").read_text(encoding="utf8"))
assert data["signature"].startswith(RUN.name) and data["split"]=="dev"
lo,hi = [data["budgets"][c] for c in ("131072","262144")]
families = {"bank":"固定 Ising","pauli":"相关 Pauli","phase":"连续相位","control":"连续 Ising",
            "mixed":"XX/ZZ 混合","exchange":"随机场 Heisenberg"}
ns = [2,3,2,4,1,2,4,2,4,6]
keys = ["bank","bank","pauli","pauli","phase","control","control","mixed","exchange","exchange"]
W,H = 1060,690
L,R = 48,1012
ink, navy, dim, rule = "#122C43","#173F59","#476075","#CFDDE4"
teal, sea, purple, rust = "#00766A","#205DA7","#6349A3","#AF441B"
soft = "#F1F6F8"
white = "#FFFFFF"
styles = {"noise":(sea,"#EDF5FF"),"learn":(teal,"#E8F6F2"),"calc":(purple,"#F2EFFE"),
          "slope":(rust,"#FFF0E4"),"plain":(navy,soft)}
fonts = Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"
for alias,fn in [("han","msyh.ttc"),("bold","msyhbd.ttc"),("math","cambria.ttc"),
                 ("it","cambriai.ttf"),("latin","segoeui.ttf"),("sem","seguisb.ttf")]:
    pdfmetrics.registerFont(TTFont(alias,str(fonts/fn)))


def text(x,y,s,size=14,face="han",color=ink,align="left",maxw=None):
    width=pdfmetrics.stringWidth(s,face,size)
    if maxw and width>maxw:
        if width>1.12*maxw:
            raise ValueError((s,width,maxw))
        size*=maxw/width
        width=maxw
    x-= {"left":0,"center":.5,"right":1}[align]*width
    if x<0 or x+width>W+.2:
        raise ValueError((s,x,width))
    for ch in s:
        if ord(ch) not in pdfmetrics.getFont(face).face.charWidths:
            raise ValueError(("missing character",ch,face,s))
    c.setFillColor(HexColor(color))
    c.setFont(face,size)
    c.drawString(x,H-y,s)
    return x+width


def line(a,b,x,y,color=rule,width=1):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(width)
    c.line(a,H-b,x,H-y)


def rect(x,y,w,h,fill,edge=None,r=0,lw=.9):
    c.setFillColor(HexColor(fill))
    if edge:
        c.setStrokeColor(HexColor(edge))
        c.setLineWidth(lw)
    c.roundRect(x,H-y-h,w,h,r,stroke=int(bool(edge)),fill=1)


def dot(x,y,r,color=ink,edge=None):
    c.setFillColor(HexColor(color))
    if edge:
        c.setLineWidth(1.8)
        c.setStrokeColor(HexColor(edge))
    c.circle(x,H-y,r,stroke=int(bool(edge)),fill=1)


def arrow(x,y,x2,color=ink):
    line(x,y,x2,y,color,1.35)
    line(x2-6,y-3.6,x2,y,color,1.35)
    line(x2-6,y+3.6,x2,y,color,1.35)


def header(title,tag,page,subtitle=None):
    rect(L,22,21,5,teal)
    text(79,30,"NATIVE DRIFTING     /     022",11,"sem",navy)
    text(R,30,tag,11.5,"bold",teal,"right")
    line(L,43,R,43)
    text(L,84,title,27,"bold",ink,maxw=964)
    if subtitle:
        text(L,112,subtitle,14,"han",dim,maxw=964)
    line(L,646,R,646)
    text(L,669,"六族十项随机过程  /  机制对照     ·     060bb7c9a2f22816     ·     模拟器结果",11.2,"han",dim)
    text(R,669,page,11,"sem",dim,"right")


def section(x,y,number,s):
    text(x,y,number,14,"sem",teal)
    text(x+33,y,s,17,"bold")


def txt_rows(x,y,lines,size=14,spacing=23,maxw=961):
    for i,s in enumerate(lines):
        text(x,y+i*spacing,s,size,"han",dim,maxw=maxw)


def table(x,y,widths,heads,rows,emph=None,h=36,fs=13.5):
    w=sum(widths)
    rect(x,y,w,h,navy)
    for i,row in enumerate([heads]+rows):
        if i and i%2:
            rect(x,y+h*i,w,h,soft)
        if i:
            line(x,y+h*(i+1),x+w,y+h*(i+1),rule,.6)
        xx=x
        for j,(s,width) in enumerate(zip(row,widths,strict=True)):
            first = j==0
            emphatic=emph and (i-1,j) in emph
            text(xx+12 if first else xx+width/2, y+i*h+h*.5+fs*.34, str(s),fs,
                 "bold" if i==0 or emphatic else "han",
                 white if i==0 else teal if emphatic else ink,"left" if first else "center",width-12)
            xx+=width




codes = "ADHPUSTI"


def val(g,k):
    return g[k]["mean"]


def ci(g,k):
    return "[{:+.4f},  {:+.4f}]".format(*g[k]["ci"])


def best(rows,keys,first):
    return {(i,first+j) for i,row in enumerate(rows) for j,k in enumerate(keys)
            if val(row,k)==min(val(row,m) for m in keys)}


def wins(block, k):
    return sum(val(g,k)==min(val(g,m) for m in codes) for g in block["cells"].values())


def overview():
    header("D 的误差最低，半参数方案继续保留 H","结果总览    /    开发模拟","01    /    06",
           "固定混合三路噪声的 P 没有达到替换 H 的条件。调整门角更新的幅度，在训练预算较少时带来了更明显的收益。")
    section(L,154,"01","八个方案在相同测量预算下的表现")
    text(R,154,"归一化能量误差越低越好   /   取六类任务等权平均",12.2,"han",dim,"right")
    traits={"A":"原 A4，三路噪声先做余弦变换","D":"各门自由学习三路噪声的权重",
            "H":"单门只取一路，直接训练角度系数","P":"按固定比例混合三路，再供给各个门",
            "U":"在 P 上把每门输入恢复为均匀分布","S":"单门只取一路，门角再除以根号二",
            "T":"保留 S 的起始角度，换用 H 的更新尺度","I":"沿用 T 的更新方法，换成 H 的初始系数"}
    order=sorted(codes,key=lambda k:val(hi["suite"],k))
    rows=[]
    for k in order:
        rows.append([k,traits[k],"100%" if k in "AD" else "50%",
                     *[f"{val(g['suite'],k):.5f}" for g in (lo,hi)],str(wins(hi,k))+" / 10"])
    marks={(i,j) for i,k in enumerate(order) for j,g in enumerate((lo,hi),3)
           if val(g["suite"],k)==min(val(g["suite"],a) for a in codes)}
    table(L,170,[75,368,109,127,127,158],["方案","区别","相对参数","低预算","高预算","高预算单项最低"],rows,marks,h=29,fs=13.2)
    txt_rows(L,456,["低、高两档上限为 131,072 和 262,144 次模拟读数。每项按原 A4 模型的实际用量匹配。同一条训练轨迹提供两档结果。"],12.6)
    section(L,498,"02","怎样选择模型")
    for i,(label,desc,col) in enumerate([
        ("优先看精度","D 两档都领先。和 A 相比，D 在高预算下的平均误差低 0.01076。",teal),
        ("希望减半参数","H 在高预算比 A 高 0.00937，通过了相对 A 的初筛。P 在两档的平均误差都略高于 H。",sea),
        ("希望更快学好","T 与 S 在相同起点出发。低预算下，改变更新尺度后，十项任务的平均误差都下降了。",purple)]):
        y=532+i*37
        rect(L,y-18,129,27,soft,r=4)
        text(L+64,y,label,13.2,"bold",col,"center")
        text(L+147,y,desc,13.7,"han",ink,maxw=810)
    text(L,630,"T、I、U 用于查原因，未作为本轮主候选。每项只有四位旧教师，结果仅用于模型筛选。",12,"han",dim)


def compare():
    header("P 和 H 各赢五项，差别集中在连续相位","主要比较    /    高预算","02    /    06",
           "P 与 H 都只用 A 一半的参数。P 固定混合三路噪声，H 每个门直接用一路。两者的初始系数、更新方法和访问次序一致。")
    section(L,154,"01","按任务类型看两种方案的差距")
    text(R,154,"差值为 P 减 H，负值表示 P 误差更低",12.6,"han",dim,"right")
    groups=[(families[f],hi["families"][f]) for f in families]+[("六族等权",hi["suite"])]
    rows=[[name,*(f"{val(g,k):.5f}" for k in "HP"),f"{val(g,'P-H'):+.5f}"] for name,g in groups]
    table(L,171,[169,96,96,106],["问题","H","P","差值"],rows,best([g for _,g in groups],"HP",1),h=29,fs=12.9)
    x0=708
    rect(535,171,477,29,soft)
    text(x0-16,191,"P 误差更低",12.7,"bold",teal,"right")
    text(x0+16,191,"H 误差更低",12.7,"bold",rust)
    for i,(_,g) in enumerate(groups):
        y=214.5+29*i
        if i==6:
            rect(535,y-14.5,477,29,soft)
        d=val(g,"P-H")*6200
        rect(min(x0,x0+d),y-5.5,abs(d),11,teal if d<0 else rust,r=1.5)
        if i<6:
            line(535,y+14.5,1012,y+14.5,rule,.55)
    line(x0,200,x0,403,navy,1)
    txt_rows(L,427,["十项中 P 的平均误差有五项较低，40 位教师中有 19 位较低。按六类等权，P 只在固定 Ising 和相关 Pauli 两类领先。",
        "事后检查发现，如果暂时拿走连续相位，其他五类平均差仅为 −0.00004。正式判断仍计入全部六类任务。"],12.6,20)
    section(L,482,"02","P 仍然未决，保留 H")
    table(L,499,[288,318,358],["事先约定的检查","进入独立复核的条件","实际结果"],[
          ["高档平均差与获胜族数","至少降低 0.01，至少四族改善","增加 0.00744，仅两族改善"],
          ["低档表现","误差不增加","增加 0.00108"],
          ["高档相对 A 的误差增量","总体不超 0.02，至少四族在 0.02 内","总体 0.01681，三族在 0.02 内"],
          ["高档相对 A 的最差一族","不超过 0.05","连续 Ising 增加 0.03964"]],h=22.4,fs=12.2)
    text(L,633,"高档差值区间包含零。P 的平均差未达到 +0.01，最差族也未越过 +0.05，故未触发搁置条件。",12.3,"han",dim)


def mechanism():
    header("从同一个起点出发，调整更新幅度的收益最明显","配对诊断    /    误差变化","03    /    06",
           "每一行都比较同一批教师。正数表示误差增加，负数表示改善。括号给出配对差的描述性 95% 区间。")
    section(L,152,"01","从 S 到 H，分三步改变训练方法")
    def block(y, items):
        rows=[]
        for k,what in items:
            row=[what]
            for b in (lo,hi):
                g=b["suite"]
                row.extend([f"{val(g,k):+.5f}",ci(g,k)])
            rows.append(row)
        table(L,y,[262,113,238,113,238],["后者减前者","低预算","低档区间","高预算","高档区间"],rows,h=26.5,fs=12.6)
    block(170,[("T-S","S 到 T    改变更新尺度"),("I-T","T 到 I     改变初始系数"),("H-I","I 到 H     改变访问顺序"),("H-S","S 到 H    全部改动")])
    txt_rows(L,329,["低预算下，从 S 换到 T，平均误差由 0.38735 降至 0.34627。40 位教师里有 34 位改善，十项任务的平均误差全部下降。",
        "高预算下，T 相比 S 仍有 25 位教师改善，不过差值区间跨零。初始系数和访问顺序的总体影响较小，各类任务会相互抵消。",
        "例如高预算下换初值，混合任务改善 0.03009，随机场任务却增加 0.02414。不能据总体均值判断初值无关紧要。"],12.7,21)
    section(L,408,"02","固定混合会同时改变单门输入分布和门之间的关联")
    block(425,[("U-H","H 到 U    混合后恢复均匀分布"),("P-U","U 到 P    保留混合后的分布"),("P-H","H 到 P    固定混合的总变化")])
    txt_rows(L,556,["U 让每个门单独看时仍收到均匀分布的数值，但门与门之间如何共享输入发生了变化。高预算误差平均增加 0.01548。",
        "直接使用混合结果时，数值更集中，P 比 U 平均低 0.00805，只抵消了部分差距。两项的区间都包含零。",
        "这些变化取决于这里的改动顺序。此前的参数秩检查只说明局部方向可区分，不能保证训练更快或最终误差更低。"],12.6,25)


def tasks():
    header("十项任务的完整成绩","逐项比较    /    各行最低误差加粗","04    /    06",
           "A、D 每门四个参数，其他方案每门两个。H 只读一路，P 固定混合三路。U、T、I 只作诊断，单项最低分在全部八组中比较。")
    for i,(g,title,sub) in enumerate([(hi,"高预算","上限 262,144 次读数"),(lo,"低预算","上限 131,072 次读数")]):
        y=147+252*i
        section(L,y,"0"+str(i+1),title)
        text(R,y,sub,12.2,"han",dim,"right")
        cells=[g["cells"][str(j)] for j in range(10)]
        table(L,y+11,[178,58]+[91]*8,["任务","比特",*codes],
              [[families[keys[j]],str(ns[j])]+[f"{val(v,k):.5f}" for k in codes] for j,v in enumerate(cells)],
              best(cells,codes,2),h=19.6,fs=12.1)


def plate(standalone=False):
    header("固定投影与单轴输入共用的量子线路","生成与训练   /   门序从左向右","NATIVE   /   022" if standalone else "05    /    06",
           "推理时抽取一份三维噪声，在两层中重复使用。每个顶点先执行局部旋转，每条相邻边再执行同一组固定 CX 和可调 Z 旋转。")
    section(L,153,"01","生成线路的一层")
    text(R,153,"以一对相邻比特为例    /    单比特任务省去边上的操作",12.5,"han",dim,"right")
    for y,i in [(207,"i"),(263,"i + 1")]:
        text(L,y+4,i,15,"math",navy)
        arrow(94,y,998)
        for xx,label,style in [(205,"X","learn"),(386,"Z","learn")]:
            col,fill = styles[style]
            rect(xx-40,y-16,80,32,fill,col,5)
            text(xx,y+5,"R"+label,15,"sem",col,"center")
    for xx in (570,825):
        line(xx,207,xx,263,ink,1.6)
        dot(xx,207,5)
        dot(xx,263,9.5,white,ink)
        line(xx-9.5,263,xx+9.5,263,ink,1.5)
        line(xx,253.5,xx,272.5,ink,1.5)
    rect(645,247,106,32,styles["learn"][1],teal,5)
    text(698,268,"RZ",15,"sem",teal,"center")
    text(698,234,"边上的旋转",12.3,"han",dim,"center")
    text(291,311,"RX 和 RZ 的角度分别训练",12.4,"bold",teal,"center")
    text(698,311,"两个 CX 都固定，角度只放在单比特门中",12.4,"han",dim,"center")
    txt_rows(L,343,["H 和 P 的各门角度都等于偏置加上斜率乘输入。H 取一路，P 将三路输入按固定符号相加再除以根号三，U 再恢复均匀分布。",
                     "四组符号为 (+++)、(+−−)、(−+−)、(−−+)。按层、位点和门类型选用，四组共用同一份噪声。部署总计 4(n−1) 个 CX。"],12.9,21)
    section(L,402,"02","训练时的一次 Bell 测量")
    text(R,402,"两条线各代表 n 个比特，按位并行制备和解码",12.6,"han",dim,"right")
    c.saveState()
    c.translate(0,-248)
    a,b=200,263
    for y in (a,b):
        arrow(129,y,940)
    for y,s in ((a,"系统"),(b,"参考")):
        text(L,y+5,s,13.2,"bold")
        text(84,y+5,"|0⟩ⁿ",16.5,"math",ink)
    def block(x,y,w,s,k):
        col,fill=styles[k]
        rect(x-w/2,y-16,w,32,fill,col,5)
        text(x,y+5,s,13.6,"bold",col,"center",w-8)
    block(163,b,36,"H","plain")
    for x in (221,748):
        dot(x,b,5.2)
        line(x,a,x,b,ink,1.7)
        dot(x,a,10,white,ink)
        line(x-10,a,x+10,a,ink,1.6)
        line(x,a-10,x,a+10,ink,1.6)
    block(367,a,196,"教师或冻结学生正向","noise")
    block(601,a,183,"学生查询的逆线路","learn")
    block(801,b,36,"H","plain")
    for y in (a,b):
        block(877,y,76,"Z 测量","plain")
    text(976,226,"全零",14,"bold",teal,"center")
    text(976,247,"成功",14,"bold",teal,"center")
    line(950,a,950,b,teal,1.5)
    text(481,244,"全零概率等于两个过程的保真度",13.2,"bold",navy,"center")

    c.restoreState()
    txt_rows(L,557,["每批固定查询和学生参考。教师侧与学生侧各自抽事件，筛选次数服从 Poisson(2)，全成功才接受，拒绝后重抽并计费。",
                     "每侧每个查询接受 k 个事件，每个移位做 k 次读数。累加正负移位的成功次数差，除以 k²，再用教师侧减学生侧。",
                     "按门角对各参数的导数加权，跨查询取平均，用 Adam 更新。推理只执行上方的生成线路，输出可作用于任意输入态。"],12.6,24)


def audit():
    header("检查起点、实际更新次数与测量成本","复核记录    /    开发模拟","06    /    06",
           "六类任务，十种任务与比特数组合，每项四位旧校准教师，每位一个训练种子。160 条新增训练和上游记录均已核验。")
    section(L,150,"01","相同预算下，各组的平均更新次数接近")
    rows=[]
    for k in codes:
        rows.append([k,*[f"{val(g['suite'],'init'+k):.5f}" for g in (lo,hi)],
                     *[f"{val(g['suite'],'paid'+k):,.0f}" for g in (lo,hi)],
                     *[f"{val(g['suite'],'visits'+k):.2f}" for g in (lo,hi)]])
    table(L,167,[74,130,130,133,133,182,182],["方案","低档初始误差","高档初始误差","低档读数","高档读数","低档每位置更新","高档每位置更新"],rows,h=22.2,fs=12.3)
    txt_rows(L,389,["两档沿用各自的评分面板，故同一起点的分数也会变化。表中读数对应入选模型的完整更新，六族等权，每步更新一个门。",
                    "每种线路有 6n−2 个移位位置。低档从同一轨迹读取，最后未完成的批次计费但不更新。训练与评估都未使用真实硬件。"],12.2,19)
    section(L,435,"02","读数与评分分开记账")
    b=data["costs"]
    txt_rows(L,461,[f"新增 T、I、P、U 共 {b['inverse']:,} 次模拟读数，含尾批 {b['tail']:,} 次。教师正向 {b['teacher']:,} 次，学生正向 {b['student']:,} 次，每次接学生逆。",
            f"新教师与学生句柄分别为 {b['handles'][0]:,}、{b['handles'][1]:,}。拒绝 {b['rejected']:,} 次，教师重放峰值 {b['max_replay']}/128。A、D、S、H 复用旧记录。",
            f"学生及 Bell 逻辑 CX 各 {b['student_cx']:,}、{b['bell_cx']:,} 次。随机场教师的门数未知。未调用实机。每次生成均用 4(n−1) 个 CX。",
            "固定 Ising 三比特与相关 Pauli 使用学习率 0.15，其余为 0.03。连续相位、混合任务每批 4 查询，其余 8，k = 32 / 批量。",
            "精确矩阵只供模拟设备与独立评分。每位教师每档两份各 256 个事件的面板，负分保留。过程距离取一减保真度后开平方。",
            "主误差为两倍师生平均距离减去师、学生各自的内部平均距离，再除以教师内部距离参考值。同源样本去掉自配对。",
            "每项先按教师作配对差，族内各尺寸等权，最后六族等权。描述性 95% t 区间用 3 个自由度。未做独立确认。"],12.3,24)


def export(path, pages):
    global c
    c=Canvas(str(path),pagesize=(W,H),pageCompression=1,invariant=1)
    c.setTitle("重复编码机制对照线路" if len(pages)==1 else "固定投影与训练尺度的十项任务对照")
    c.setAuthor("NativeDrifting")
    for fn in pages:
        fn()
        c.showPage()
    c.save()


def build():
    assert len(hi["teachers"])==len(lo["teachers"])==40 and data["costs"]["inverse"]==38504284
    assert data["decision"]["verdict"]=="保留 H，P 未决" and data["decision"]["follow_up"]==["T-S"]
    for b in (lo,hi):
        for r in b["teachers"].values():
            for k in ("P-H","U-H","P-U","T-S","I-T","H-I"):
                assert abs(r[k]-r[k[0]]+r[k[2]])<1e-12
    assert sum(val(f,"P-H")<0 for f in hi["cells"].values())==5
    assert sum(val(f,"T-S")<0 for f in lo["cells"].values())==10
    assert sum(val(f,"P-A")<=.02 for f in hi["families"].values())==3
    assert sum(x["P-H"]<0 for x in hi["teachers"].values())==19
    assert [sum(x["T-S"]<0 for x in b["teachers"].values()) for b in (lo,hi)]==[34,25]
    other=sum(val(f,"P-H") for k,f in hi["families"].items() if k!="phase")/5
    assert round(other,5)==-.00004
    export(OUT/"results.pdf",[overview,compare,mechanism,tasks,plate,audit])
    export(OUT/"circuit.pdf",[lambda:plate(True)])
    for pdf,number,name in [("circuit",1,"circuit"),("results",4,"scores")]:
        subprocess.run(["pdftoppm","-f",str(number),"-l",str(number),"-png","-singlefile",
                        "-scale-to","2200",pdf+".pdf",name],cwd=OUT,check=True)
    pages=[p.extract_text() for p in PdfReader(OUT/"results.pdf").pages]
    assert len(pages)==6
    for b in (lo,hi):
        for k in codes:
            assert f"{val(b['suite'],k):.5f}" in pages[0]
            for r in b["cells"].values():
                assert f"{val(r,k):.5f}" in pages[3]
        for k in ("H-S","T-S","I-T","H-I","P-U","U-H","P-H"):
            assert f"{val(b['suite'],k):+.5f}" in pages[2]
    assert "38,504,284" in pages[5]
    print("Verified 160 scores, 16 averages, contrasts and resource totals.")


if __name__=="__main__":
    build()
