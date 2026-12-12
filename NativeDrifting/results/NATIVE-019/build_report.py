"""Create the vector circuit plates and the NATIVE-019 report from the verified comparison."""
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
RUN = ROOT/"runs/NATIVE-019/b80ef4a0caa2d7e5"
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
    text(79,30,"NATIVE DRIFTING     /     019",11,"sem",navy)
    text(R,30,tag,11.5,"bold",teal,"right")
    line(L,43,R,43)
    text(L,84,title,27,"bold",ink,maxw=964)
    if subtitle:
        text(L,112,subtitle,14,"han",dim,maxw=964)
    line(L,646,R,646)
    text(L,669,"六族十项随机过程  /  开发初筛     ·     b80ef4a0caa2d7e5     ·     模拟器结果",11.2,"han",dim)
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



def gate(x,y,axis,k):
    color,fill = [styles["noise"],styles["learn"],styles["calc"]][k]
    rect(x-29,y-15,58,30,fill,color,5)
    text(x-20,y+5,"R",17,"it",color)
    text(x-9,y+8,axis,10,"math",color)
    text(x+2,y+5,"x"+"₀₁₂"[k],16,"math",color)


def diagram(standalone=False):
    header("重复噪声编码怎样扩展到多比特线路","通用结构   /   沿线路从左向右执行",
           "L  ×  G" if standalone else "02    /    05",
           "每次生成只抽一份噪声。各层复用相同输入，轮换它们所控制的旋转轴。每次重放固定同一输入和训练参数。")
    rect(L,136,R-L,55,soft,r=5)
    text(65,170,"三维输入",14,"bold")
    text(158,170,"x = √3 (2z − 1)       z ∼ U[0, 1]³",16.5,"math",navy)
    for j,col in enumerate([sea,teal,purple]):
        dot(445+j*85,165,5,col)
        text(458+j*85,170,"x"+"₀₁₂"[j],17,"math",col)
    text(987,170,"颜色标明当前门使用的噪声分量",12.2,"han",dim,"right")
    section(L,231,"01","一层的门序    /    用四比特链展示")
    text(R,231,"层号从 0 开始    ·    图示第 0 层",12.5,"han",dim,"right")
    ys = [300+55*j for j in range(4)]
    for x,title in [(222,"每个顶点依次执行单比特旋转"),(605,"每条边用两个固定 CX 夹一个单比特旋转"),(939,"下一层")]:
        text(x,265,title,12.5,"bold",navy,"center")
    rect(349,276,504,214,"#F7F9FC",r=6)
    for y in ys:
        arrow(78,y,880)
    for i,y in enumerate(ys):
        text(48,y+5,"q"+"₀₁₂₃"[i],16.5,"it",ink)
        for p,axis in enumerate("YXZ"):
            gate(140+p*81,y,axis,(i+p)%3)
        x = 433+165*i
        if i<3:
            for dx in (-55,55):
                h = x+dx
                line(h,y,h,y+55,ink,1.5)
                dot(h,y,4.4)
                dot(h,y+55,8.2,white,ink)
                line(h-8,y+55,h+8,y+55,ink,1.3)
                line(h,y+47,h,y+63,ink,1.3)
            gate(x,y+55,"Z",i)
    rect(891,277,115,213,soft,rule,7)
    for i,y in enumerate(ys):
        text(948,y+4,"Y  ←  x"+"₀₁₂"[(i+1)%3],15,"math",[teal,purple,sea,teal][i],"center")
    section(L,528,"02","每个旋转门只接收一个分量")
    text(50,562,"Y 门角",13,"bold")
    text(123,562,"s x",17,"math",teal)
    text(214,562,"X、Z 与边上的 Z 门角",13,"bold")
    text(394,562,"b + s x",17,"math",teal)
    text(552,562,"各门独立训练自己的 b 或 s，所有生成样本共享参数。",13,"han",dim)
    txt_rows(50,595,["图中门内标的是旋转轴与噪声来源。第 l 层第 i 个顶点从 (i + l) mod 3 开始，Y、X、Z 依次取三个分量，出边与 Y 同源。",
                     "完整模型重复两层。换比特数只增减顶点与边。孤立顶点保留单比特部分。右列标出下一层 Y 门重新分配的输入。"],12.8,23)


def overview():
    header("同样的 CX 数，参数更少，跨任务误差仍高于方案 A","研究规划   /   开发初筛","01    /    05",
           "本轮统一使用两层开放链和三维连续噪声，覆盖 1、2、3、4、6 比特。比较对象是随机幺正过程的分布，误差越低越好。")
    d = hi["suite"]["matched4"]
    m = hi["suite"]["means"]
    for i,(label,value,col) in enumerate([("方案 A  /  K = 4",f"{m['A4']:.4f}",teal),
            ("重复编码  /  匹配用量",f"{m['matched4']:.4f}",navy),
            ("六族等权平均差",f"{d['mean']:+.4f}",rust),("重复编码胜出教师",f"{d['wins']} / 40",navy)]):
        x = L+245*i
        rect(x,138,229,79,soft,r=6)
        text(x+16,163,label,12.6,"bold",dim)
        text(x+16,202,value,27,"sem",col)
    section(L,259,"01","每类任务的配对差")
    text(R,259,"高档上限 262,144    /    新模型的用量不超过对应 A4 快照",12.5,"han",dim,"right")
    x = lambda v: 444+3400*v
    for t in [-.06,-.02,0,.02,.06,.10,.14]:
        xx = x(t)
        line(xx,294,xx,497,rust if t==.02 else navy if t==0 else rule,1.05 if t in (0,.02) else .6)
        text(xx,287,f"{t:+.2f}" if t else "0",11,"latin",dim,"center")
    for i,(k,s) in enumerate(families.items()):
        a = hi["families"][k]["matched4"]
        left,right = a["ci"]
        y = 311+34*i
        color = rust if a["mean"]>.02 else teal
        text(L,y+4,s,13,"bold",navy)
        line(x(left),y,x(right),y,color,1.9)
        dot(x(a["mean"]),y,5,color)
        text(R,y+5,f"{a['mean']:+.4f}",14,"sem",color,"right")
    txt_rows(L,522,["每个点表示重复编码减 A4，线段为描述性 95% 配对区间。橙色竖线表示预设的 +0.02 实用容差。两族的点估计在容差内。",
                    "每项只用 4 位旧校准教师、1 个训练种子。整体差值的描述性区间为 [ +0.0153, +0.0585 ]。当前证据只用于决定下一步。"],12.7,22)
    rect(L,570,964,56,soft,r=6)
    text(64,603,"研究决策",14,"bold",teal)
    txt_rows(165,592,["先拆开输入变换、每个门能看到的噪声分量数与额外 Y 旋转三种影响，再决定扩大哪种架构。",
                      "当前版本未达到扩样条件。暂停针对双比特 Ising 的专门改动，固定与连续两项仍纳入统一评估。"],13,21,823)


def details():
    header("十项任务都用同一套线路生成规则","主分析   /   开发数据","03    /    05",
           "A4 和 A8 分别使用 4 和 8 个固定余弦特征。两次配对各自取对应 A 的存档用量，所以两列重复编码误差会略有差异。")
    rows,emph = [],set()
    for i,n in enumerate(ns+[None]):
        r = hi["cells"][str(i)] if n else hi["suite"]
        m = r["means"]
        a,b = r["matched4"],r["matched8"]
        rows.append([families[keys[i]] if n else "六族等权",str(n or "—"),f"{m['initial']:.4f}",
            f"{m['A4']:.4f}",f"{m['matched4']:.4f}",f"{a['mean']:+.4f}",
            f"{m['A8']:.4f}",f"{m['matched8']:.4f}",f"{b['mean']:+.4f}",f"{a['wins']}/{a['count']}"])
        for j,k in [(3,4),(6,8)]:
            if m["A"+str(k)]<=m["matched"+str(k)]:
                emph.add((i,j))
            if m["A"+str(k)]>=m["matched"+str(k)]:
                emph.add((i,j+1))
    table(L,141,[166,62,94,84,96,94,84,96,94,94],
          ["任务","比特","新模型初值","A4","匹配 A4","差值 4","A8","匹配 A8","差值 8","对 A4 胜数"],
          rows,emph,h=30,fs=12.4)
    txt_rows(L,528,["高档上限 262,144。粗体分别表示同一用量配对内的最低误差。先平均同族各尺寸，再给六个族相同权重。胜数按教师计。",
                     "A4 在十项平均误差上均较低。六比特随机场上，新模型相对 A8 的点估计略低，但两者的绝对误差都大，且每项仅四位教师。",
                     "每位教师使用相同的两份新评分面板，每份各 256 个事件。A 的旧参数直接重评分，子集和面板不同，勿与旧总表直接相减。"],12.8,24)
    text(L,615,"A4 和 A8 各用 40 份旧模型。高档按 A8 用量配对时，六族等权差为 +0.0445，重复编码在 6/40 位教师上更低。",12.5,"han",navy)


def resources():
    header("把部署门数、训练读数和参数量分开比较","资源与计分   /   有限读数模拟","04    /    05",
           "所有已有对照均用方案 A 的共享 QDM 存档。新模型逐项采用 A4 锁定的学习率、测量方式与批次。初始角的总期望平方和对齐。")
    section(L,153,"01","同样两层开放链，单次执行的资源")
    rows = [[str(n),14*n-4,4*(6*n-2),8*(6*n-2),4*(n-1),8*n-2,6*n-2] for n in sorted(set(ns))]
    table(L,171,[96,145,142,145,139,148,149],["比特","新模型参数","A4 参数","A8 参数","各模型 CX","新模型旋转","A 旋转"],rows,h=24,fs=12.2)
    text(L,337,"旋转数也等于轮换的移位位置数。新模型每轮多 2n 个位置。输入带来的增益与偏置共用移位读数，逐查询回传。",12.6,"han",dim)
    section(L,376,"02","两档预算的六族等权结果")
    rows = []
    for k,g in [("131,072",lo),("262,144",hi)]:
        d = g["suite"]
        m = d["means"]
        rows.append([k,f"{m['A4']:.4f}",f"{m['matched4']:.4f}",f"{d['matched4']['mean']:+.4f}",
            f"{m['paidA4']:,.0f}",f"{m['paidMatched4']:,.0f}",f"{m['full']:.4f}",f"{d['mixed']['mean']:+.4f}"])
    table(L,393,[122,103,120,101,129,133,130,126],["读数上限","A4","匹配 A4","配对差","A4 读数","匹配后读数","同上限误差","减 A 均值"],
          rows,{(0,1),(1,1)},h=26,fs=12.1)
    text(L,492,"粗体比较 A4 及匹配模型。最后两列用新模型在上限内的末次完整更新，并减去同上限下 A4 与 A8 的平均分。",12.4,"han",dim)
    b = data["cost"]
    txt_rows(L,521,[f"40 条新增训练共 {b['inverse']:,} 次模拟读数。教师正向 {b['teacher']:,} 次，学生正向 {b['student']:,} 次，每次都执行学生逆。",
        f"新教师和学生句柄各 {b['handles'][0]:,}、{b['handles'][1]:,} 个。拒绝 {b['rejected']:,} 次，教师峰值重放 {b['max_replay']}/128，未完成尾批 {b['unused_tail']:,} 次。",
        f"学生与 Bell 操作分别用 {b['student_cx']:,}、{b['bell_cx']:,} 个逻辑 CX。随机场教师为黑盒，无法给出含教师的总门数。",
        "全局 Bell 测过程保真度 F。Poisson(2) 全成功筛选，正负移位，教师吸引减学生排斥。真值仅用于设备模拟和独立评分。",
        "令 D = √(1−F)，主分数用两倍师生平均距离减去两个同源平均距离，再除以教师自身平均距离。评分样本同源去对角。"],12.3,23)


def plan():
    header("下一次比较只改变一个因素","后续规划   /   尚未执行","05    /    05",
           "方案 A 本身也会反复使用同一份噪声。两端模型直接相减，无法把差距单独归因于重复编码。先把两个端点放进同一套开关。")
    section(L,154,"01","沿同一条路径连接 A4 和当前模型")
    table(L,177,[132,177,186,139,330],["阶段","输入分量","每个 X、Z 或边角","前置 Y 编码","与上一行相比"],
          [["A4","标准化余弦","三分量与偏置","无","原有密集映射，作为起点"],
           ["对照一","标准化均匀","三分量与偏置","无","只换输入的边缘分布"],
           ["对照二","标准化均匀","一个分量与偏置","无","只限制每个角可用的输入"],
           ["当前模型","标准化均匀","一个分量与偏置","有","每个顶点每层多一个 Y 旋转"]],h=34,fs=13)
    txt_rows(L,372,["先在同一批开发教师上补齐中间两组。统一初始化尺度和读数规则。另做按参数量或按完整轮换次数匹配的敏感性检查。",
                     "这条路径能定位哪一步最值得追查。交互效应仍可能存在，必要时再补反向顺序。全程按教师配对，不按任务挑选最优线路。"],12.8,23)
    section(L,438,"02","检验跨任务适用性")
    for j,(a,b) in enumerate([("离散与混合","相同先验同时提供给两种模型。比较连续、离散及混合输入时重训双方，防止先验信息只给一方。"),
            ("规模增长","在相同任务族内检查不同 n 的误差、移位轮数和梯度信噪比。分开改变噪声维度与深度。"),
            ("独立验证","锁定统一规则与对称调参预算，按配对方差规划新教师数量。分族报告不确定性和实际成本。")]):
        y = 471+j*38
        text(54,y,a,13.5,"bold",teal)
        text(188,y,b,12.6,"han",dim,maxw=818)
    rect(L,574,964,54,soft,r=6)
    txt_rows(65,596,["本轮预定扩样条件为总体差不高于 +0.02，至少四族不高于 +0.02，且任一族不超过 +0.05。",
                    "总体差为 +0.0369，只有两族在容差内。连续 Ising 与 XX/ZZ 混合两族超过 +0.05。暂缓扩大当前版本。"],12.6,19)


def export(path, pages):
    global c
    c=Canvas(str(path),pagesize=(W,H),pageCompression=1,invariant=1)
    c.setTitle("通用重复噪声编码线路" if len(pages)==1 else "重复噪声编码与方案 A 的十项比较")
    c.setAuthor("NativeDrifting")
    for fn in pages:
        fn()
        c.showPage()
    c.save()


def build():
    assert data["decision"]=="hold" and data["cost"]["inverse"]==10485760
    file = OUT/"cross-benchmark.pdf"
    export(file,[overview,diagram,details,resources,plan])
    export(OUT/"graph-circuit.pdf",[lambda:diagram(True)])
    subprocess.run(["pdftoppm","-png","-singlefile","-scale-to","2300","graph-circuit.pdf","graph-circuit"],cwd=OUT,check=True)
    pages = PdfReader(file).pages
    content = "\n".join(p.extract_text() for p in pages)
    assert len(pages)==5 and "重复噪声编码" in content
    for d in list(hi["cells"].values())+[hi["suite"]]:
        for key in ("A4","A8","matched4","matched8","initial"):
            assert f"{d['means'][key]:.4f}" in content
    print("Verified five pages and all scores in the main table.")


if __name__=="__main__":
    build()
