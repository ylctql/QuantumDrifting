"""Create the vector circuit plates and the NATIVE-021 report from the verified comparison."""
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
RUN = ROOT/"runs/NATIVE-021/9e54c562aff28661"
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
    text(79,30,"NATIVE DRIFTING     /     021",11,"sem",navy)
    text(R,30,tag,11.5,"bold",teal,"right")
    line(L,43,R,43)
    text(L,84,title,27,"bold",ink,maxw=964)
    if subtitle:
        text(L,112,subtitle,14,"han",dim,maxw=964)
    line(L,646,R,646)
    text(L,669,"六族十项随机过程  /  机制对照     ·     9e54c562aff28661     ·     模拟器结果",11.2,"han",dim)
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




codes = ["A","D","S","H","R"]
names = ["A   原方案 A4","D   三路均匀输入","S   每门一路","H   去掉 R 的 Y 门","R   每层加 Y 门"]
traits = ["三路噪声先做余弦变换","三路噪声直接参与算角","每个门只取一路","与 S 能表示同一类线路","上一轮的重复编码模型"]


def val(g,k):
    return g[k]["mean"]


def ci(g,k):
    return "[{:+.4f},  {:+.4f}]".format(*g[k]["ci"])


def best(rows,keys,first):
    return {(i,first+j) for i,row in enumerate(rows) for j,k in enumerate(keys)
            if val(row,k)==min(val(row,m) for m in keys)}


def overview():
    header("D 的平均误差最低，H 用一半参数接近 A",
           "实验结果   /   两档测量预算","01    /    06",
           "五种方案在相同的十项任务上比较。分数越低，生成的随机过程分布越接近目标。深色粗体标出每档最低平均误差。")
    section(L,151,"01","从方案 A 逐步改到上一轮的重复编码线路")
    rows = []
    for i,k in enumerate(codes):
        rows.append([names[i],traits[i],["100%","100%","50%","50%","59%–63%"][i],
                     f"{val(hi['suite'],'init'+k):.4f}",f"{val(lo['suite'],k):.4f}",
                     f"{val(hi['suite'],k):.4f}",f"{val(hi['suite'],k)-val(hi['suite'],'A'):+.4f}" if i else "—"])
    emph = {(codes.index(min(codes,key=lambda k:val(d["suite"],k))),j) for j,d in [(4,lo),(5,hi)]}
    table(L,171,[180,242,119,96,99,100,128],
          ["方案","每个门怎么用噪声","参数量 / A","初始误差","低预算","高预算","高预算减 A"],rows,emph,h=34,fs=13)
    txt_rows(L,397,["初始误差用高预算的评分样本计算。低、高两档上限分别为 131,072、262,144 次读数，实际按 A 每次保存模型时的用量对齐。",
                     "各规模先在同一类任务中平均，再让六类任务各占六分之一。低预算和高预算来自同一条训练轨迹。"],12.8,21)
    section(L,468,"02","这张表能告诉我们什么")
    for i,(label,s) in enumerate([
        ("看平均精度","D 在两档预算下都排第一，高预算在十项中拿到七个最低分。它对 A 的优势仍有不确定性。"),
        ("看参数效率","H 的参数量是 A 的一半，高预算误差仅高 0.0094。这个平均值接近 A，尚不能证明两者等效。"),
        ("看新增旋转","R 在高预算下排最后。增加 Y 门后，原有门平均得到的更新次数减少，新增门的收益还不稳定。")]):
        y = 495+46*i
        rect(L,y,964,38,soft,r=5)
        text(62,y+24,label,13.6,"bold",teal)
        text(188,y+24,s,13.3,"han",navy,maxw=809)


def guide():
    header("A、D、S、H、R 各自改了什么","方案说明   /   以两比特线路为例","02    /    06",
           "每次生成抽三个均匀随机数，记作 z。两层共用这一份 z。每个门有自己的系数，所有样本共享这些系数。换一份 z 就能生成新线路。")
    section(L,147,"01","看一个旋转门怎样算角度")
    txt_rows(L,171,["逐个分量计算 x = √3 (2z − 1) 或 c = √2 cos(πz)。w·x 和 w·c 表示三路加权求和，u、v 各代表从 x 中预先指定的一路。"],13.1)
    rows = [
        ["A   原 A4","(b + w·c) / 2","每个门用常数和三路余弦输入，4 指四个特征。","40","10"],
        ["D   三路均匀输入","(b + w·x) / 2","沿用 A 的初值和更新顺序，改用均匀输入。","40","10"],
        ["S   每门一路","(b + w u) / √2","从 D 保留偏置和一路系数，各门可选不同路。","20","10"],
        ["H   去掉 R 的 Y 门","b + w u","沿用 R 的初值和更新顺序，跳过全部 Y 门。","20","10"],
        ["R   每层加 Y 门","同 H，另加 RY(a v)","每层每个比特先绕 Y 转一次，只训练乘数 a。","24","14"]]
    table(L,187,[162,172,416,107,107],["方案","门角","怎么得到","系数个数","门角个数"],rows,h=31,fs=13)
    txt_rows(L,397,["第一层第一个比特的 RX 在 S、H、R 中都只读第 2 路。只改第 1 路，这个角度就保持原值。R 在它前面的 RY 会读第 1 路。",
                    "把 S 的偏置和斜率都除以 √2，就得到角度完全相同的 H。实际训练时两者的初值、缩放、更新顺序不同，学到的线路可能不同。"],12.9,22)
    section(L,458,"02","为什么还要看短 H")
    text(R,458,"两比特固定 Ising    /    教师 0    /    高预算",12.5,"han",dim,"right")
    t = hi["teachers"]["c0-t000"]
    full = round(10*t["visitsH"])
    common = round(10*t["commonR"])
    extra = round(14*t["visitsR"]) - common
    txt_rows(L,482,[f"每步只选一个门更新。R 共更新 {common+extra} 次，其中 {extra} 次用在 Y 门上。取同一条 H 训练记录的前 {common} 步，就能逐步对齐 R 的共有门。"],12.9)
    scale = 545 / max(full,common+extra)
    for i,(name,n,y_count,key) in enumerate([("完整 H",full,0,"paidH"),("短 H",common,0,"paidPrefix"),("R",common,extra,"paidR")]):
        y = 496 + 35*i
        text(L,y+18,name,13.3,"bold",navy)
        rect(152,y,n*scale,25,teal)
        text(164,y+17,f"共有门  {n} 次",12.5,"bold",white)
        if y_count:
            rect(152+n*scale,y,y_count*scale,25,rust)
            text(164+n*scale,y+17,f"Y 门  {y_count} 次",12.5,"bold",white)
        text(R,y+18,f"{t[key]:,} 次模拟读数",13.2,"han",navy,"right")
    txt_rows(L,622,["短 H 和 R 对齐了共有门的更新次数和顺序，用掉的读数不同。短 H 只用来分析提前停止的影响，不参与同预算排名。"],13)


def mechanism():
    header("把 0.0369 的平均误差差距逐步拆开","机制对照   /   正值表示误差增加","03    /    06",
           "把 H 提前停下的结果叫短 H。停下时，原有门的更新顺序和次数与 R 完全一致，具体停在哪一步因教师而异。")
    section(L,151,"01","每次改动后，平均误差变了多少")
    items = [("D-A","A → D","取消余弦变换"),("S-D","D → S","每个门从三路改成一路"),
             ("H-S","S → H","调整缩放、初值和更新顺序"),("prefix-H","H → 短 H","减少原有门的更新次数"),
             ("R-prefix","短 H → R","保留原有门更新次数，再加 Y 门"),("R-A","A → R","所有改动合计")]
    rows=[]
    for k,move,s in items:
        rows.append([move,s,f"{val(lo['suite'],k):+.4f}",f"{val(hi['suite'],k):+.4f}",
                     ci(hi['suite'],k),f"{hi['suite'][k]['positive']} / 40"])
    table(L,174,[130,279,108,108,214,125],["比较方向","改动","低预算","高预算","高预算 95% 区间","误差增加例数"],rows,h=32,fs=13)
    txt_rows(L,423,["最后一列按 40 位教师计。差值由未舍入结果计算。短 H 只做诊断，使用的读数较少。五项改动的效果可能互相抵消。",
                     "高预算下，三路改成一路后有 36 位教师误差上升。这个改动同时减少了参数，仍需分开检验输入和参数量的作用。"],12.6,21)
    section(L,485,"02","少更新能解释一半以上的差距吗？")
    rows=[]
    for label,g in [("低预算",lo["suite"]),("高预算",hi["suite"])]:
        rows.append([label,f"{val(g,'prefix-H'):.4f}",f"{val(g,'R-A')/2:.4f}",f"{val(g,'half'):+.4f}",ci(g,"half")])
    table(L,500,[128,182,182,192,280],["读数预算","缩短 H 的代价","总差距的一半","前两列数值之差","差值的描述性 95% 区间"],rows,h=27,fs=12.6)
    txt_rows(L,605,["低预算下，少更新的代价超过总差距的一半。高预算下，两个数只差 0.0010，区间跨过零，无法确认是否过半。",
                    "这里测的是提前结束 H 训练的影响。即使给 R 追加同样多的训练机会，误差也未必会等量下降。"],12.5,20)


def tasks():
    header("十项任务中，哪些方法表现更好","逐项结果   /   各行粗体为同预算最低误差","04    /    06",
           "A 为原方案，D 保留三路输入，S 和 H 只取一路，R 额外加入 Y 旋转。短 H 是训练中途的结果，不参与排名。")
    for i,(g,title,sub) in enumerate([(hi,"高预算","上限 262,144 次读数"),(lo,"低预算","上限 131,072 次读数")]):
        y = 147+252*i
        section(L,y,"0"+str(i+1),title)
        text(R,y,sub,12.2,"han",dim,"right")
        cells=[g["cells"][str(j)] for j in range(10)]
        table(L,y+11,[217,72,112,112,112,112,112,115],["任务","比特","A","D","S","H","R","短 H"],
              [[families[keys[j]],str(ns[j])]+[f"{val(v,k):.4f}" for k in codes+["prefix"]] for j,v in enumerate(cells)],
              best(cells,codes,2),h=19.6,fs=12.1)


def plate(standalone=False):
    header("五种方案共用的量子线路","生成与训练   /   门序从左向右","NATIVE   /   021" if standalone else "05    /    06",
           "推理时抽取一份三维噪声，在两层中重复使用。每个顶点先执行局部旋转，每条相邻边再执行同一组固定 CX 和可调 Z 旋转。")
    section(L,153,"01","生成线路的一层")
    text(R,153,"以一对相邻比特为例    /    单比特任务省去边上的操作",12.5,"han",dim,"right")
    rect(117,174,116,119,"#FFF5EF",r=6)
    for y,i in [(207,"i"),(263,"i + 1")]:
        text(L,y+4,i,15,"math",navy)
        arrow(94,y,998)
        for xx,label,style in [(175,"Y", "slope"),(304,"X","learn"),(431,"Z","learn")]:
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
    text(175,311,"只有 R 加入",12.4,"bold",rust,"center")
    text(363,311,"全部模型保留",12.4,"bold",teal,"center")
    text(698,311,"两个 CX 都固定，角度只放在单比特门中",12.4,"han",dim,"center")
    txt_rows(L,344,["A、D 的每个可调门都能使用三路输入。S、H、R 的每个门只读一路，在不同门和层之间轮换。R 的 Y 门只训练乘数。",
                     "S 与 H 能表示同一类线路。H 直接沿用 R 原有门的初值和角度写法，按 R 的更新顺序跳过 Y 门。"],12.9,21)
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
    header("怎样读这次比较","复核记录   /   开发模拟","06    /    06",
           "六类任务、十种任务与比特数组合，每项四位旧校准教师，每位一个种子。120 条新训练均通过核验，40 条短 H 全部可用。")
    section(L,153,"01","为什么相同的读数不等于相同的更新次数")
    rows=[]
    for i,k in enumerate(codes+["prefix"]):
        init = names[i] if i<5 else "短 H   只作诊断"
        pre = "Prefix" if k=="prefix" else k
        key = "commonR" if k=="prefix" else "visits"+k
        rows.append([init,"8n − 2" if k=="R" else "6n − 2"]+
                    [f"{val(g['suite'],'paid'+pre):,.0f}" for g in (lo,hi)]+
                    [f"{val(g['suite'],key):.2f}" for g in (lo,hi)])
    table(L,171,[210,130,143,143,169,169],["方案","移位位置","低档读数","高档读数","低档每位置更新","高档每位置更新"],rows,h=25.5,fs=12.6)
    txt_rows(L,375,["n 是比特数。每步只更新一个位置。表中计入选中模型的完整更新，六类等权。短 H 每个位置的更新次数与 R 的共有门对齐。",
                     "实际对齐依据是每份 A 存档的用量，末批无法完成时不更新。H 和 R 高档总用量接近，但 R 多出 2n 个 Y 门位置。"],12.5,20)
    section(L,435,"02","读数与评分分开记账")
    b=data["costs"]
    txt_rows(L,461,[f"新增 D、S、H 共 {b['inverse']:,} 次模拟读数，含尾批 {b['tail']:,} 次。教师正向 {b['teacher']:,} 次，学生正向 {b['student']:,} 次，每次接学生逆。",
            f"新教师与学生句柄分别为 {b['handles'][0]:,}、{b['handles'][1]:,}。拒绝 {b['rejected']:,} 次，教师重放峰值 {b['max_replay']}/128。A 与 R 复用旧记录。",
            f"学生及 Bell 逻辑 CX 各 {b['student_cx']:,}、{b['bell_cx']:,} 次。随机场教师的门数未知。未调用实机。每次生成均用 4(n−1) 个 CX。",
            "固定 Ising 三比特与相关 Pauli 使用学习率 0.15，其余为 0.03。连续相位、混合任务每批 4 查询，其余 8，k = 32 / 批量。",
            "精确矩阵只供模拟设备与独立评分。每位教师每档两份各 256 个事件的面板，负分保留。过程距离取一减保真度后开平方。",
            "主误差为两倍师生平均距离减去师、学生各自的内部平均距离，再除以教师内部距离参考值。同源样本去掉自配对。",
            "每项先按教师作配对差，族内各尺寸等权，最后六族等权。描述性 95% t 区间用 3 个自由度。未做独立确认。"],12.3,24)


def export(path, pages):
    global c
    c=Canvas(str(path),pagesize=(W,H),pageCompression=1,invariant=1)
    c.setTitle("重复编码机制对照线路" if len(pages)==1 else "重复噪声编码的五种方案与十项任务")
    c.setAuthor("NativeDrifting")
    for fn in pages:
        fn()
        c.showPage()
    c.save()


def build():
    assert not lo["missing"] and not hi["missing"] and len(hi["teachers"])==40
    assert hi["decision"].startswith("未决") and data["costs"]["inverse"]==28878213
    assert sum(val(g,"S-D")>0 for g in hi["cells"].values())==9
    assert hi["suite"]["S-D"]["positive"]==36
    assert sum(min(codes,key=lambda k:val(g,k))=="D" for g in hi["cells"].values())==7
    report = OUT/"results.pdf"
    export(report,[overview,guide,mechanism,tasks,plate,audit])
    export(OUT/"circuit.pdf",[lambda:plate(True)])
    for pdf,number,name in [("circuit",1,"circuit"),("results",4,"scores")]:
        subprocess.run(["pdftoppm","-f",str(number),"-l",str(number),"-png","-singlefile",
                        "-scale-to","2200",pdf+".pdf",name],cwd=OUT,check=True)
    pages=PdfReader(report).pages
    assert len(pages)==6
    example=pages[1].extract_text()
    assert all(s in example for s in ("共有门  178 次","共有门  255 次","Y 门  72 次","160,291","235,828","236,043"))
    contrasts=pages[2].extract_text()
    scores=pages[3].extract_text()
    for b in (lo,hi):
        for r in b["cells"].values():
            for k in codes+["prefix"]:
                assert f"{val(r,k):.4f}" in scores
        for k in ("D-A","S-D","H-S","prefix-H","R-prefix","R-A"):
            assert f"{val(b['suite'],k):+.4f}" in contrasts
    assert "28,878,213" in pages[5].extract_text()
    print("Verified the two-qubit example, all 120 cell scores, contrasts and the bill.")


if __name__=="__main__":
    build()
