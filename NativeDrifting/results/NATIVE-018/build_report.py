"""Create the vector circuit plates and the NATIVE-018 report from the verified comparison."""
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
RUN = ROOT/"runs/NATIVE-018/64b9089798cce07c"
data = json.loads((RUN/"comparison.json").read_text(encoding="utf8"))
assert data["signature"].startswith(RUN.name) and data["split"]=="dev"
groups = [data["groups"][k] for k in ("5","0")]
tasks = ["连续 Ising","四条固定 Ising"]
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
    text(79,30,"NATIVE DRIFTING     /     018",11,"sem",navy)
    text(R,30,tag,11.5,"bold",teal,"right")
    line(L,43,R,43)
    text(L,84,title,27,"bold",ink,maxw=964)
    if subtitle:
        text(L,112,subtitle,14,"han",dim,maxw=964)
    line(L,646,R,646)
    text(L,669,"双比特随机过程  /  开发诊断     ·     64b9089798cce07c     ·     模拟器结果",11.2,"han",dim)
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


def gate(x,y,axis,arg,style,width):
    color,fill=styles[style]
    rect(x-width/2,y-17,width,34,fill,color,5,1.1)
    f=16.6
    chunks=[("R","it",f,0),(axis,"math",10,3.5),("("+arg+")","math",f,0)]
    widths=[pdfmetrics.stringWidth(s,fn,sz) for s,fn,sz,_ in chunks]
    if sum(widths)>width-6:
        raise ValueError((arg,sum(widths),width))
    start=x-sum(widths)/2
    for s,fn,sz,offset in chunks:
        start=text(start,y+5+offset,s,sz,fn,color)


def cx(x,top,gap):
    line(x,top,x,top+gap,ink,1.9)
    dot(x,top,5.3)
    dot(x,top+gap,10.1,white,ink)
    line(x,top+gap-10,x,top+gap+10,ink,1.6)
    line(x-10,top+gap,x+10,top+gap,ink,1.6)


def draw_layer(mode,y):
    gap=61
    placements=[]
    for i,j in enumerate(("₀","₁")):
        placements += [("rz",i,134,"κu"+j,"noise",78),("rx",i,222,"a"+j,"learn",68),
                       ("rz",i,304,"b"+j,"learn",68)]
    if mode=="compact":
        placements += [("ry",0,404,"r₀","calc",66),("ry",1,404,"r₁","calc",66),
                       ("cx",0,468),("rx",0,537,"p","calc",68),("rz",1,537,"q","calc",68),
                       ("cx",0,606),("ry",0,670,"ℓ₀","calc",66),("ry",1,670,"ℓ₁","calc",66)]
    else:
        placements += [("cx",0,363),("rz",1,421,"g′","slope",74),("cx",0,478),
                       ("ry",0,541,"κu₀","noise",78),("ry",1,541,"κu₁","noise",78),
                       ("cx",0,603),("rz",1,655,"h","learn",63),("cx",0,708)]
    for i,j in enumerate(("₀","₁")):
        placements += [("rx",i,774,"c"+j,"learn",68),("rz",i,897,"d"+j+" + s"+j+"u"+j,"learn",136)]
    assert [(op,w) for op,w,*_ in placements]==[(op,w) for op,w,_ in data["gates"][mode]]
    if mode=="compact":
        rect(354,y-32,367,gap+64,"#F9F8FF",r=7)
    else:
        rect(346,y-32,144,gap+64,"#FFFAF5",r=7)
    for i,s in enumerate(["q₀","q₁"]):
        text(49,y+i*gap+5,s,18,"it",navy)
        arrow(76,y+i*gap,1007)
    for op,i,x,*rest in placements:
        if op=="cx":
            cx(x,y,gap)
        else:
            gate(x,y+i*gap,op[1].upper(),*rest)


def circuit_plate(standalone=False):
    header("C2 双比特生成线路","线路图   /   从左向右执行","C2    /    FIXED CX" if standalone else "02    /    06")
    text(L,113,"输入是任意双比特态。每次独立抽取两个均匀随机数，同一条线路的各次编码复用这对输入。",13.3,"han",dim)
    text(R,113,"u₀, u₁ ∼ U[−1, 1]      κ = 0.25",16,"math",navy,"right")
    section(L,156,"01","紧凑实现    /    两个固定 CX")
    text(R,156,"默认执行门表    ·    16 个单比特旋转",12.5,"han",dim,"right")
    draw_layer("compact",206)
    text(537,314,"中间六个紫色角由噪声和两个逻辑角共同计算，不单独训练。",12.5,"han",purple,"center")
    line(L,332,R,332)
    section(L,366,"02","等价展开    /    四个固定 CX")
    text(R,366,"用于定位参数    ·    14 个单比特旋转",12.5,"han",dim,"right")
    draw_layer("direct",413)
    line(421,493,421,513,rust,1.3)
    line(421,513,239,513,rust,1.3)
    dot(239,513,2.6,rust)
    text(48,519,"首个奇偶旋转",14,"bold",rust)
    text(161,519,"R",17,"it",rust)
    text(171,522,"Z",10.5,"math",rust)
    text(179,519,"(g′)",17,"math",rust)
    text(484,519,"两种门表对同一组参数实现相同的幺正过程。",13.5,"han",dim)
    rect(L,544,964,49,"#F1F6F8",r=6)
    text(65,575,"原 C2",14,"bold")
    text(135,575,"g′ = g",18,"math")
    text(225,575,"12 个参数",13,"han",dim)
    line(330,556,330,581)
    text(362,575,"本次变体",14,"bold",rust)
    text(455,575,"g′ = g + λu₀",18,"math",rust)
    text(585,575,"13 个参数",13,"han",dim)
    text(698,575,"λ 从 0 起步，与 g 共用一组移位读数。",12.7,"han",navy)
    for x,k,tag in [(48,"noise","固定噪声编码"),(245,"learn","共享参数参与的门"),(488,"calc","等价分解得到的角"),(715,"slope","改动位置")]:
        col,fill=styles[k]
        rect(x,612,16,13,fill,col,2)
        text(x+24,624,tag,12.6,"han",col)
    dot(868,618,4)
    text(882,624,"控制位",12.4)
    dot(952,618,6.3,white,ink)
    line(946,618,958,618,ink)
    line(952,612,952,624,ink)
    text(966,624,"目标位",12.4)


def signed(x):
    return f"{x:+.4f}"


def overview():
    header("放宽一处编码，有限读数下的误差没有下降","结构诊断   /   主要结果","01    /    06",
           "C2 原版的非局部变化存在上界。让一个输入调节奇偶旋转，白盒拟合能利用这个自由度，当前的 QDM 训练未见收益。")
    section(L,156,"01","相同总读数上限下的分布误差")
    text(R,156,"越低越好    /    粗体为同一行训练模型的最低值",12,"han",dim,"right")
    rows=[]
    emph=set()
    for i,g in enumerate(groups):
        for b in ("131072","262144"):
            v=g[b]["means"]
            d=g[b]["pairs"]["extra-base"]
            means=[v[k] for k in ("A","base","extra")]
            emph.add((len(rows),3+means.index(min(means))))
            rows.append([tasks[i],f"{int(b):,}",f"{g['initial']:.4f}" if b=="262144" else "—",
                         *[f"{x:.4f}" for x in means], signed(d["mean"]),f"{d['wins']} / 8"])
    table(L,176,[158,118,112,108,110,117,136,105],
          ["双比特任务","总读数上限","C2 初值","A + QDM","原 C2","C2 加 λ","变体减原版","变体胜数"],rows,emph,34)
    text(L,368,"A 是共享角度网络，取 K = 4、8 等权平均。两版 C2 从相同的初值出发，初始误差仅用高档面板评分。",12.4,"han",dim)
    section(L,409,"02","高档预算下，每位教师的配对差")
    text(R,409,"每个小圆点代表一位教师。横线是均值的描述性 95% t 区间。",12.3,"han",dim,"right")
    sx,ex=233,761
    xx=lambda v: sx+(v+.025)/.045*(ex-sx)
    for tick in (-.02,-.01,0,.01,.02):
        pos=xx(tick)
        line(pos,442,pos,544,navy if tick==0 else rule,1.1 if tick==0 else .65)
        text(pos,561,f"{tick:+.2f}" if tick else "0",11.4,"latin",dim,"center")
    text(sx,435,"变体更好",11.8,"bold",teal)
    text(ex,435,"原版更好",11.8,"bold",rust,"right")
    text(790,435,"均值与区间",11.8,"bold",dim)
    for idx,g in enumerate(groups):
        y=464+idx*58
        d=g["262144"]["pairs"]["extra-base"]
        lo,hi=d["ci"]
        text(L,y+5,tasks[idx],14.4,"bold")
        for j,v in enumerate(d["delta"]):
            dot(xx(v),y+[-4,3,-2,4,-3,2,-1,3][j],3.6,teal if v<0 else rust)
        line(xx(lo),y+13,xx(hi),y+13,navy,2)
        dot(xx(d["mean"]),y+13,4.2,navy)
        text(790,y+5,signed(d["mean"]),15.5,"sem",ink)
        text(790,y+22,f"[{signed(lo)}, {signed(hi)}]",12.4,"latin",dim)
    rect(L,584,964,43,soft,r=5)
    text(63,611,"判断",14.2,"bold",teal)
    text(122,611,"两项区间上端均未低于 −0.02，暂缓扩大训练。每项复用 8 位校准教师、每位 2 个种子，结论限于开发数据。",13,"han",ink)


def bound():
    header("原 C2 的一个非局部指标，跨度上限约为 0.0612","结构诊断   /   解析上界","03    /    06",
           "把输入和输出侧的局部旋转消去，可以直接考察门的非局部性质。这里的 J 只度量一个方向，不代表全部纠缠能力。")
    rect(L,134,964,102,soft,r=6)
    text(66,163,"J(U)  =  |Tr[ S Uᵀ S U ]| / 4                 S = Y ⊗ Y",18,"math",navy)
    text(66,194,"J(U)  =  |cos g cos h − sin g sin h cos(κu₀) cos(κu₁)|",18,"math",navy)
    text(66,220,"原 C2 的 g 和 h 固定。两项余弦的乘积只能在 cos²(κ) 和 1 之间变化。",12.8,"han",dim)
    line(709,151,709,218)
    text(732,164,"同一组参数下的跨度上界",13.2,"bold",teal)
    text(732,202,"ΔJ  ≤  sin²(0.25)  ≈  0.0612",20,"math",teal)
    section(L,273,"01","每位教师的 J 最小值与最大值")
    text(R,273,"线段仅连接极值，固定教师的取值是四个离散点。",12.2,"han",dim,"right")
    for i,g in enumerate(groups):
        x=48+502*i
        col=sea if i==0 else purple
        text(x,305,tasks[i],15,"bold",col)
        text(x+453,305,f"平均跨度  {g['span']:.4f}",13.5,"bold",col,"right")
        u=lambda v: x+59+386*v
        for tick in (0,.25,.5,.75,1):
            line(u(tick),322,u(tick),478,rule,.65)
            text(u(tick),493,f"{tick:g}",11.3,"latin",dim,"center")
        for j,r in enumerate(g["targets"]):
            y=330+19.3*j
            a,b=r["quantiles"][0],r["quantiles"][-1]
            text(x+2,y+4,f"T{j:02}",11.2,"sem",dim)
            line(u(a),y,u(b),y,col,2.1)
            dot(u(a),y,3.3,col)
            dot(u(b),y,3.3,col)
        rect(x,509,456,45,soft,r=5)
        text(x+10,537,"任意允许区间平均至少遗漏",13,"han",dim)
        text(x+440,539,f"{100*g['omitted']:.1f}%",22,"sem",rust,"right")
    line(L,577,L+386*data["width"],577,rust,4)
    text(85,581,"同一横轴比例下的原 C2 最大跨度。每位教师的允许区间可以放在任意位置，已按覆盖质量最大化。",12.5,"han",dim)
    text(L,604,"连续格取两份留出面板共 2,048 个事件，遗漏率是经验值。固定格枚举四个等概率原子。遗漏率不是主误差下界。",12.4,"han",dim)
    text(L,626,"理论依据    Makhlin (2002), arXiv:quant-ph/0002045    ·    J 为第一项局部不变量模的平方根。详细推导随报告附上。",11.7,"han",dim)
    c.linkURL("https://arxiv.org/abs/quant-ph/0002045",(L,H-630,385,H-612),relative=0,thickness=0)


def symmetry():
    header("新增斜率有独立作用，零点附近有一阶抵消","解析示例   /   训练后的补充分析","04    /    06",
           "令 H = J²，以避开绝对值的折点。保持其余参数不变，给 λ 换符号等价于给第一个输入换符号。因此 H 的分布关于 λ 对称。")
    section(L,154,"01","把单个输入与整体分布分开看")
    rect(L,175,964,90,soft,r=6)
    text(65,203,"∂H / ∂λ  =  u₀ · ∂H / ∂g",18,"math",navy)
    text(324,203,"当 λ = 0，H 对原 12 个参数的导数都是第一个输入的偶函数。新增导数是奇函数。",13.1,"han",ink)
    text(65,241,"一般角度下，这个非零奇函数无法由旧导数线性组合得到。对称输入取期望时，正负输入的一阶变化却恰好抵消。",13.1,"han",dim)
    section(L,305,"02","一个能直接算出的例子")
    text(R,305,"g = π/4       h = 0       H = (1 − sin(2λu₀)) / 2",16,"math",navy,"right")
    def chart(x,right=False):
        title="H 的方差随 λ 变化" if right else "不同斜率下，H 随输入的变化"
        text(x,343,title,14.3,"bold",navy)
        left,top,w,h=x+53,373,395,126
        for m in range(3):
            y=top+(1-m*.5)*h
            line(left,y,left+w,y,rule,.8)
            text(left-11,y+4,(["0","0.0625","0.125"] if right else ["0","0.5","1"])[m],11.5,"latin",dim,"right")
        for s,label in zip([-1,0,1],["−π/4","0","π/4"] if right else ["−1","0","1"]):
            px=left+(s+1)*w/2
            line(px,top,px,top+h,rule,.7)
            text(px,top+h+18,label,12.5,"math",dim,"center")
        text(left+w+15,top+h+18,"λ" if right else "u₀",13.5,"math",navy)
        if right:
            shapes=[(purple,lambda s:1-math.sin(math.pi*s)/(math.pi*s) if s else 0)]
        else:
            shapes=[(dim,lambda s:.5),(teal,lambda s:.5-.5*math.sin(s*math.pi/2)),(rust,lambda s:.5+.5*math.sin(s*math.pi/2))]
        for col,fn in shapes:
            path=c.beginPath()
            for j in range(201):
                px=left+w*j/200
                py=H-(top+h*(1-fn((j-100)/100)))
                (path.moveTo if j==0 else path.lineTo)(px,py)
            c.setLineWidth(2.1)
            c.setStrokeColor(HexColor(col))
            c.drawPath(path)
        if right:
            dot(left+w/2,top+h,3.5,purple)
            text(left+w/2,547,"Var(H) = [1 − sin(4λ) / (4λ)] / 8    ≈    λ² / 3",15,"math",purple,"center")
        else:
            for j,(col,s) in enumerate([(teal,"λ = π/4"),(dim,"λ = 0"),(rust,"λ = −π/4")]):
                xx=left+j*139
                line(xx,542,xx+19,542,col,2.5)
                text(xx+26,547,s,14,"math",col)
    chart(48)
    chart(550,True)
    rect(L,573,964,55,soft,r=5)
    text(63,606,"适用范围",14,"bold",teal)
    txt_rows(165,595,["左右两图均由解析式生成。H 的光滑统计量在零点一阶导数为零，跨度仍可随 |λ| 线性增长。",
                      "QDM 还读取局部旋转信息。仅凭这个对称性无法断言完整训练梯度为零，需另测信号和方差。"],12.7,20,825)


def diagnostic():
    header("白盒拟合找到的解优于当前训练结果","白盒诊断   /   四个起点","05    /    06",
           "白盒拟合可以直接读取教师过程并优化分布误差。它展示了可达到的解，不能当作相同读数下的成绩，也不保证全局最优。")
    section(L,155,"01","相同留出面板上的平均分布误差")
    rows=[]
    emph=set()
    for i,g in enumerate(groups):
        m=g["262144"]["means"]
        diff=g["262144"]["pairs"]["white_extra-white_base"]
        lo,hi=diff["ci"]
        row=[tasks[i]]+[f"{m[k]:.4f}" for k in ("base","extra","white_base","white_extra")]
        row+= [f"{signed(diff['mean'])}  [{signed(lo)}, {signed(hi)}]",f"{diff['wins']} / 8"]
        rows.append(row)
        emph.add((i,1 if m["base"]<=m["extra"] else 2))
        emph.add((i,3 if m["white_base"]<=m["white_extra"] else 4))
    table(L,173,[142,110,110,108,108,284,102],
          ["双比特任务","原版 QDM","加 λ QDM","原版白盒","加 λ 白盒","白盒变化 [配对 95% 区间]","变体胜数"],rows,emph,h=34,fs=13.2)
    txt_rows(L,300,["粗体分别比较 QDM 和白盒内部较低的误差。两项任务中，原版 C2 的白盒拟合在各自 8 位教师上均优于原版 QDM。",
                    "这段差距包括目标函数、真值访问和多起点的共同影响。白盒拟合没有把教师真值传给有限读数训练。"],13.3,21)
    section(L,367,"02","新增斜率在有限读数下只学到了较小的幅度")
    rows=[]
    for i,g in enumerate(groups):
        for k,n in [("extra","有限读数"),("white_extra","白盒拟合")]:
            base="base" if k=="extra" else "white_base"
            val=g["lambda"]["finite_mean_abs" if k=="extra" else "white_mean_abs"]
            rows.append([tasks[i],n,f"{val:.4f}",f"{g[base]['span']:.4f}",f"{g[k]['span']:.4f}",
                         f"{g[base]['w1']:.4f}",f"{g[k]['w1']:.4f}"])
    table(L,386,[155,119,119,141,144,144,142],
          ["双比特任务","训练方式","平均 |λ|","原版 J 跨度","变体 J 跨度","原版 J 距离","变体 J 距离"],rows,h=31,fs=13.1)
    text(L,565,"J 距离为生成与教师 J 分布之间的一维 Wasserstein 距离，越小越好。每份生成模型抽 4,096 个输入，仅作诊断。",12.7,"han",dim)
    rect(L,584,964,43,soft,r=5)
    text(63,611,"下一步",14,"bold",teal)
    text(143,611,"检查 λ 从零起步时的梯度与测量噪声，再决定是否改初始化。放宽一个指标不足以保证整体分布更准确。",13,"han",ink)


def method():
    header("训练读数、模型选择与独立评分","复现说明   /   资源账","06    /    06",
           "每次训练读数执行教师或学生正向过程，再执行学生逆过程。矩阵拟合、结构核验与留出评分另计，全程使用模拟器。")
    section(L,151,"01","单次全局 Bell 读出")
    text(376,151,"每条横线代表两比特寄存器。每对比特同步执行相同的制备和解码操作。",12.6,"han",dim)
    a,b=200,263
    for y in (a,b):
        arrow(129,y,940)
    for y,s in ((a,"系统"),(b,"参考")):
        text(L,y+5,s,13.2,"bold")
        text(84,y+5,"|00⟩",16.5,"math",ink)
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
    txt_rows(L,309,["每批 8 个查询，轮换 10 个移位位置。两侧各抽 Poisson(2) 次全成功筛选，拒绝后重抽并计费。每侧每查询接受 4 个锚点。",
                    "各锚点正负移位各读 4 次。每侧累计成功次数差除以 16。两侧差值取均值更新 g，先乘首个输入再取均值更新 λ。Adam 步长 0.03。"],12.6,21)
    section(L,368,"02","新增 32 条轨迹的实际调用")
    b=data["accounts"]
    table(L,384,[154,152,146,165,142,205],
          ["教师正向","学生正向","学生逆","拒绝次数","重放峰值","全部逻辑 CX"],
          [[f"{b[k]:,}" for k in ("teacher","student","inverse","rejected")]+[f"{b['max_replay']} / 128",
            f"{b['teacher_cx']+b['student_cx']+b['bell_cx']:,}"]],h=31)
    text(L,468,f"总计 {b['inverse']:,} 次读数，含未完成尾批。新教师句柄 {b['handles'][0]:,}，学生句柄 {b['handles'][1]:,}。学生正向或逆每次 2 CX。",12.6,"han",dim)
    section(L,509,"03","白盒拟合及主指标")
    optim=data["optim"]
    n=sum(o["converged"] for o in optim.values())
    txt_rows(L,533,["每位教师、每种结构用两个训练末值和两个随机起点作 L-BFGS-B 拟合。学生用 9 × 9 节点，连续教师用 10 × 10 节点。",
                    f"固定教师枚举四个原子。按 16 × 16 求积选初值或终值，{n}/128 次优化达到收敛判据，保留全部教师。留出面板不参与选择。",
                    "评分使用两份各 1,024 个新事件的面板。以过程保真度 F 定义距离 D，归一化能量误差为"],12.6,20)
    text(L,600,"D = √(1 − F)          S = [2 E D(P,Q) − E D(P,P′) − E D(Q,Q′)] / E D(P,P′)",17.5,"math",navy)
    text(L,624,"P 为教师，Q 为学生，撇号表示独立事件。同源去对角，分母复用固定参考值。原模型与 A 分别来自 NATIVE-016、014。",12,"han",dim)


def export(path, pages):
    global c
    c=Canvas(str(path),pagesize=(W,H),pageCompression=1,invariant=1)
    c.setTitle("C2 双比特生成线路" if len(pages)==1 else "C2 双比特 Ising 结构诊断")
    c.setAuthor("NativeDrifting")
    for fn in pages:
        fn()
        c.showPage()
    c.save()


def build():
    plate=OUT/"c2-circuit.pdf"
    export(plate,[lambda: circuit_plate(True)])
    subprocess.run(["pdftocairo","-svg",plate.name,plate.with_suffix(".svg").name],cwd=OUT,check=True)
    subprocess.run(["pdftoppm","-singlefile","-scale-to","2400","-png",plate.name,plate.stem],cwd=OUT,check=True)
    report=OUT/"c2-structure.pdf"
    export(report,[overview,circuit_plate,bound,symmetry,diagnostic,method])
    pages=PdfReader(report).pages
    assert len(pages)==6
    content="\n".join(p.extract_text() for p in pages)
    for g in groups:
        for v in g["262144"]["means"].values():
            assert f"{v:.4f}" in content, v
    assert "C2 双比特生成线路" in content and "8,388,608" in content
    print(f"Verified {len(pages)} pages, two gate schedules, headline scores and total bill.")


if __name__=="__main__":
    build()
