"""NATIVE-031. Run research/normalization_curves.py verify first, then build with ReportLab, pypdf and Poppler."""
import math
from pathlib import Path
from statistics import mean
import subprocess
import sys
from pypdf import PdfReader
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / "research"))
from run import read, digest, canonical
from curve_progress import Progress

RUN = ROOT / "runs/NATIVE-031/65e5f4ba20f99caa"
W, H = 800, 590
DARK, INK, MUTED = "#102F43", "#233F51", "#4B6679"
RULE, WASH, WHITE = "#D4E0E4", "#F0F5F6", "#FFFFFF"
BLUE, ORANGE, GREEN, PURPLE = "#3E5CB0", "#C05415", "#00786B", "#766092"
COLORS = [BLUE, ORANGE, GREEN]
WIDTHS, ALPHAS = [4, 6], [0, .5, 1]
MODES = ["local", "global"]
LABELS = ["不归一化", "部分归一化", "完全归一化"]
for name, filename in (("reg", "msyh.ttc"), ("bold", "msyhbd.ttc")):
    pdfmetrics.registerFont(TTFont(name, "C:/Windows/Fonts/" + filename))


def collect():
    man, data = (read(RUN / (k+".json")) for k in ("manifest", "summary"))
    sig = digest(canonical(man))
    assert sig.startswith(RUN.name) and data["signature"] == sig
    assert man["split"] == "development" and data["decision"] == "endpoint_favored"
    for p, sha in man["files"].items():
        assert digest((ROOT / p).read_bytes()) == sha, p
    config = read(ROOT / "research/protocols/NATIVE-031.json")
    assert config["alphas"] == ALPHAS and config["widths"] == WIDTHS
    assert data["paths"] == 288 and data["unavailable"] == 0
    assert digest((RUN / "curves.png").read_bytes()) == data["plot_sha256"]
    bills = []
    tail = 0
    for path in RUN.glob("n*-a*.json"):
        record = read(path)
        b = record["body"]
        assert digest(canonical(b)) == record["sha256"] and b["signature"] == sig
        n, t, r, m, a = b["key"]
        assert path.name == f"n{n}-t{t:03}-r{r}-{m}-a{ALPHAS.index(a)}.json"
        state = b["state"]
        assert not state["missing"]
        bills.append(state["executed"])
        tail += state["points"]["total"][-1]["tail"]
    assert len(bills) == data["paths"] and sum(b["inverse"] for b in bills) == data["total_reads"]
    assert data["total_reads"] == 288 * config["total"][-1]
    areas = {(z["n"], z["mode"], z["alpha"]):z["area"] for z in data["areas"]}
    grid = {(z["n"],z["mode"],z["alpha"],z["axis"],z["budget"]):z for z in data["curves"]}
    for i, v in areas.items():
        pts = [(math.log2(k), grid[i+("total",k)]["R"]) for k in config["total"][1:]]
        auc = sum((r+s)*(y-x)/2 for (x,r),(y,s) in zip(pts,pts[1:])) / (pts[-1][0]-pts[0][0])
        assert math.isclose(v, auc, abs_tol=1e-12)
    for z in data["comparisons"]:
        assert math.isclose(z["delta"], mean(areas[n,z["mode"],.5] - areas[n,z["mode"],z["reference"]]
                                              for n in WIDTHS), abs_tol=1e-12)
    return data, config["total"], bills, tail, areas, grid


def txt(x,y,s,size=13,col=INK,b=False,align="left"):
    face = "bold" if b else "reg"
    width = pdfmetrics.stringWidth(s, face, size)
    x -= width * {"left":0, "center":.5, "right":1}[align]
    assert x >= 9 and x+width < W-9 and 0 < y < H, (s,x,y,width)
    c.setFillColor(HexColor(col))
    c.setFont(face,size)
    c.drawString(x,H-y,s)


def mid(x,y,s,size=13,col=INK,b=False):
    txt(x,y,s,size,col,b,"center")


def line(x,y,x2,y2,color=RULE,w=1):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(w)
    c.line(x,H-y,x2,H-y2)


def rect(x,y,w,h,col):
    c.setFillColor(HexColor(col))
    c.rect(x,H-y-h,w,h,fill=1,stroke=0)


def marker(x,y,i,r=3):
    c.setFillColor(HexColor(COLORS[i]))
    if i == 0:
        c.circle(x,H-y,r,stroke=0,fill=1)
    elif i == 1:
        c.rect(x-r,H-y-r,2*r,2*r,stroke=0,fill=1)
    else:
        c.saveState()
        c.translate(x,H-y)
        c.rotate(45)
        c.rect(-r,-r,2*r,2*r,stroke=0,fill=1)
        c.restoreState()


def page(idx,tag,title,sub):
    txt(32,29,"NATIVE DRIFTING    /    031      •      广义 QDM",11,GREEN,True)
    txt(768,29,tag,11,MUTED,True,"right")
    line(32,40,768,40)
    txt(32,78,title,25,DARK,True)
    txt(32,105,sub,14,INK)
    line(32,551,768,551)
    txt(32,574,"两层 Ising  /  A4     ·     4、6 比特各 12 个目标，每个训练 2 次     ·     有限测量模拟，开发集",10.8,MUTED)
    txt(768,574,f"0{idx}    /    05" if full else "NATIVE-031",10.5,GREEN,True,"right")


def end(n,a,m="local"):
    return grid[n,m,a,"total",caps[-1]]


def legend(x,y,i):
    line(x,y,x+26,y,COLORS[i],2.4)
    marker(x+13,y,i,3.6)
    txt(x+36,y+5,f"α = {ALPHAS[i]}   {LABELS[i]}",13,COLORS[i],True)


def overview():
    ratio = mean(end(n,.5)["updates"] for n in WIDTHS)/mean(end(n,1)["updates"] for n in WIDTHS)-1
    page(1,"局部读出    /    同样的测量预算",f"部分归一化比完全归一化多更新约 {ratio:.0%}，最终误差却更高",
         "曲线越低，模型生成的分布越接近目标。每组的三种方法从相同起点出发，各用约 419 万次测量。")
    for i in range(3):
        legend(103+215*i,135,i)
    for j,n in enumerate(WIDTHS):
        left = 32+380*j
        x0, x1, y0, y1 = left+36, left+337, 188, 353
        txt(left,172,f"{n} 比特",16,DARK,True)
        txt(left+77,172,"全局相对误差 R",12.2,MUTED)
        def xpos(v):
            return x0 if not v else x0+(x1-x0)*(1+math.log2(v/caps[1]))/8
        def ypos(v):
            return y1-(y1-y0)*v/.9
        for tick in [0,.2,.4,.6,.8]:
            y = ypos(tick)
            line(x0,y,x1,y)
            txt(x0-10,y+4,f"{tick:.1f}",11.5,MUTED,False,"right")
        for k,s in [(0,"初始"),(1,"3.3"),(5,"13"),(9,"52"),(13,"210"),(15,"419")]:
            x = xpos(caps[k])
            line(x,y1,x,y1+4,MUTED)
            mid(x,y1+19,s,11.5,MUTED)
        for i,a in enumerate(ALPHAS):
            pts = [(xpos(k),ypos(grid[n,"local",a,"total",k]["R"])) for k in caps]
            for p,q in zip(pts,pts[1:]):
                line(*p,*q,COLORS[i],2.2)
            for x,y in pts[1:]:
                marker(x,y,i,2.5)
        c.setFillColor(HexColor(DARK))
        c.circle(x0,H-pts[0][1],3.4,fill=1,stroke=0)
        mid((x0+x1)/2,394,"累计测量次数（万次，正数按对数排列）",11.7,MUTED)
        rect(left,408,356,25,WASH)
        cols = [left+k for k in [38,119,215,310]]
        for x,t in zip(cols,["α","更新次数","全程平均 R","最终 R"]):
            mid(x,425,t,12,INK,True)
        stats = [(end(n,a)["updates"],areas[n,"local",a],end(n,a)["R"]) for a in ALPHAS]
        for i,(a,values) in enumerate(zip(ALPHAS,stats)):
            y = 451+i*24
            marker(left+12,y-5,i,3.2)
            mid(cols[0],y,str(a),13,COLORS[i],True)
            for k,num in enumerate(values):
                best = k>0 and num==min(v[k] for v in stats)
                mid(cols[k+1],y,f"{num:,.0f}" if not k else f"{num:.4f}",13,DARK if best else INK,best)
    txt(32,534,"全程平均 R 覆盖 3.3 万至 419 万次测量，每翻一倍占相同权重。每个规模内，粗体标出该列最低误差。",11.9,MUTED)
    c.showPage()


def access():
    page(2,"读出方式    /    辅助比较","4 比特时全局读出更好，6 比特时局部读出更好",
         "每条横线表示用完约 419 万次测量后的全局相对误差 R，越短越好。三种归一化设置都出现了这个变化。")
    for i,(color,text) in enumerate([(GREEN,"局部读出  ·  看选中的一对"),(PURPLE,"全局读出  ·  看所有位是否全零")]):
        x = 142+278*i
        rect(x,130,22,11,color)
        txt(x+32,141,text,13,color,True)
    for j,n in enumerate(WIDTHS):
        left = 32+j*380
        x0, w = left+64, 242
        txt(left,187,f"{n} 比特",17,DARK,True)
        txt(left+86,186,"最终 R",13,MUTED)
        for tick in [0,.3,.6,.9]:
            x = x0 + w*tick/.9
            line(x,204,x,444,RULE,1)
            mid(x,464,f"{tick:g}",12,MUTED)
        for i,a in enumerate(ALPHAS):
            y = 224+i*85
            txt(x0-11,y+16,f"α = {a}",12.7,DARK,True,"right")
            vals = [end(n,a,m)["R"] for m in MODES]
            for u,(v,color) in enumerate(zip(vals,[GREEN,PURPLE])):
                z = y+u*25
                span = w*v/.9
                rect(x0,z-7,span,14,color)
                txt(x0+span+7,z+5,f"{v:.3f}",13.5,color,v==min(vals))
    rect(32,488,736,48,WASH)
    txt(46,510,"两种方法训练时看到的信息不同，最后都用相同的全局标准评分。",13,DARK,True)
    txt(46,528,"这里只比较两个规模的末次平均误差。数据无法确定更大规模下的趋势，也不能证明贫瘠高原问题已解决。",11.5,MUTED)
    c.showPage()



def heading(y, pos, labels):
    rect(32,y-17,736,25,DARK)
    for x,s in zip(pos,labels):
        mid(x,y,s,11.8,WHITE,True)


def scores():
    page(3,"完整结果    /    测量和全局评分","每种方法的训练起点、全程表现和终点",
         "粗体标出同一规模、同一读出下三种 α 的最优均值。全程 R 为主指标，末次的 C 越大越好，D 和 R 越小越好。")
    pos = [64,132,195,282,369,455,543,625,714]
    heading(143,pos,["比特","读出","α","全程 R","末次 C","末次 D","末次 R","更新次数","教师调用"])
    for j,n in enumerate(WIDTHS):
        y = 172+176*j
        rect(32,y-16,736,23,WASH)
        ini = grid[n,"local",0,"total",0]
        txt(42,y,f"{n} 比特      共同起点",11.5,DARK,True)
        for x,metric in zip(pos[4:7],"CDR"):
            mid(x,y,f"{ini[metric]:.5f}",11.5,MUTED)
        for m_idx,m in enumerate(MODES):
            rows = [[areas[n,m,a],*[end(n,a,m)[k] for k in ("C","D","R","updates","teacher_reads")]] for a in ALPHAS]
            for i,(a,row) in enumerate(zip(ALPHAS,rows)):
                yy = y+24+74*m_idx+22*i
                mid(pos[0],yy,str(n),12)
                mid(pos[1],yy,["局部","全局"][m_idx],12,[GREEN,PURPLE][m_idx])
                mid(pos[2],yy,str(a),12)
                for k,v in enumerate(row):
                    winner = k<4 and v == (max if k==1 else min)(r[k] for r in rows)
                    mid(pos[k+3],yy,f"{v:.5f}" if k<4 else f"{v:,.0f}",12,DARK if winner else INK,winner)
            line(32,y+76+74*m_idx,768,y+76+74*m_idx)
    txt(32,518,"每行 12 个目标，各用两个训练种子和两组独立的 64 + 64 个样本评分。步骤和调用次数为每条轨迹的平均值。",11.6,MUTED)
    txt(32,538,"用 1 − √(1 − F) 求教师和学生各自的组内相似度 A、B（去对角）及交叉相似度 C。D = A + B − 2C，R = D / (A + B)。",11.4,MUTED)
    c.showPage()


def checks():
    page(4,"配对检验    /    资源核验","全程比较支持 α = 1 小幅领先 α = 0.5",
         "下表用 α = 0.5 的全程平均 R 减去对照值。正数表示中点误差较高。局部读出的两行用于预先约定的判断。")
    cols = [78,170,266,367,467,641]
    heading(141,cols,["读出","对照","4 比特差值","6 比特差值","两者等权","配对差的 97.5% 描述区间"])
    for j,z in enumerate(data["comparisons"]):
        y = 170+j*24
        if j==1:
            rect(32,y-17,736,24,"#E5F4EF")
        row = ["局部" if z["mode"]=="local" else "全局",f"α = {z['reference']}",
               *[f"{z['differences'][str(n)]:+.5f}" for n in WIDTHS],f"{z['delta']:+.5f}",
               f"[ {z['lo']:+.5f},  {z['hi']:+.5f} ]"]
        for x,s in zip(cols,row):
            mid(x,y,s,12,GREEN if j==1 else INK,j==1)
    line(32,253,768,253)
    txt(32,276,"每个目标内先平均两组评分和两次训练。横轴取以 2 为底的对数，对 15 个正预算点作梯形积分后除以横轴跨度。",12)
    txt(32,295,"两个规模内分别按目标配对重抽 10,000 次。两项主比较各取 1.25% 与 98.75% 分位。全局读出只作辅助比较。",12)
    txt(32,314,"中点末次的 C、D 都较起点改善，但必须在两个规模都胜过两端且两个区间上界均小于零，才进入独立确认。",12)
    txt(32,333,"局部中点对 α = 1 的区间下界仅略高于零，对 α = 0 的区间包含零。未检验 α = 1 和 α = 0 之间的胜负。",12)
    txt(32,370,"实际模拟资源   /   288 条轨迹全部核验，辅助预算无缺失",15,DARK,True)
    def summed(k):
        return sum(b[k] for b in bills)
    def both(k):
        return sum(b[side][k] for b in bills for side in ("P","Q"))
    peak = max(b[side]["peak"] for b in bills for side in ("P","Q"))
    cx = sum(summed(k+"_cx") for k in ("teacher","student","bell"))
    txt(32,395,f"总测量 {data['total_reads']:,}，其中教师正向 {summed('teacher'):,}、学生正向 {summed('student'):,}，每次还要查询逆一次。",12)
    txt(32,416,f"提议 {both('handles'):,} 次，拒绝 {both('rejected'):,} 次，补抽 {both('retry'):,} 次。每事件峰值 {peak} 次，上限 128，超限丢弃 {both('over_cap')} 次。",12)
    txt(32,437,f"逻辑 CX 共 {cx:,} 个。末批未更新仍计费 {tail:,} 次。辅助比较 32 至 1,024 步及 32,768 至 524,288 次教师调用。",12)
    txt(32,458,"训练采用模拟的一位测量。精确收缩仅供模拟设备及独立评分，评分不回传。预算截点复用同一轨迹，未重复收费。",12)
    rect(32,482,736,53,WASH)
    txt(46,503,"来源    runs/NATIVE-031/"+RUN.name+"/summary.json     ·     development     ·     正式种子 311213",11.5,DARK,True)
    txt(46,522,"不含选型、自检、实机或独立确认。固定学习率，没有按方法调参。原始表、收据和输入摘要见同一签名目录。",11.4,MUTED)
    c.showPage()


def circuit():
    page(5,"训练线路    /    推理","一次测量怎样影响生成器的更新",
         "每条线代表 n 个量子比特。Y 为教师或当前学生提供的参考事件，X 为学生生成的查询。门下方为参考寄存器。")
    for y,s in [(168,"系统"),(230,"参考")]:
        txt(47,y+4,s,13,INK,True)
        txt(97,y+4,"|0>",13)
        line(128,y,722,y,DARK,1.5)
    for x in (228,526):
        line(x,168,x,230,DARK,1.6)
        c.setFillColor(HexColor(DARK))
        c.circle(x,H-230,4.5,fill=1,stroke=0)
        c.setStrokeColor(HexColor(DARK))
        c.circle(x,H-168,10,fill=0,stroke=1)
        line(x,158,x,178,DARK,1.5)
    for x,y,w,s in [(163,230,41,"H"),(304,168,73,"源 Y"),(430,168,123,"查询逆 X†"),(579,230,41,"H")]:
        rect(x-w/2,y-17,w,34,GREEN)
        mid(x,y+5,s,13,WHITE,True)
    rect(627,149,121,100,DARK)
    mid(687,193,"Z 基测量",14,WHITE,True)
    mid(687,217,"返回一位",12,WHITE)
    mid(370,248,"筛选使用原查询，移位时只改一个门角",11.7,MUTED)
    steps = [
      ("抽取候选","教师、学生各自独立提供匿名事件。每次新提议抽取 N ~ Poisson(2)，N > 120 时拒绝。",
       "用同一事件的新副本测 N 次，全通过才接受。局部每次随机选一对要求 00，全局要求全部为零。"),
      ("失败与补抽","连续失败 j 次后，以 (j − 1 + α) / j 的概率换新事件再试，否则本次输出记零。",
       "通过后固定该事件，查询门角分别移位 ±π/2，各测 4 次。每次提议最多用 128 个副本。"),
      ("算出方向","正负成功率相减。局部移位只抽影响区 S 内的站点，差值乘 |S|，全局直接用差值。",
       "每个查询每侧平均 4 个输出。教师减学生，再乘查询的四维特征，对 8 个查询取平均。"),
      ("更新与推理","随机遍历门，每步只更新一个门的四个系数。Adam 学习率 0.03，β 为 0.9 和 0.999，ε 为 1e-8。",
       "推理只抽取一次潜变量，正向运行两层 Ising 学生电路，用 4(n − 1) 个 CX，无需教师。")]
    for i,(key,a,b) in enumerate(steps):
        y = 301+i*66
        line(32,y-23,768,y-23)
        txt(32,y,f"0{i+1}   {key}",13,GREEN,True)
        txt(161,y,a,12)
        txt(161,y+21,b,12)
    c.showPage()


if __name__ == "__main__":
    with Progress("NATIVE-031 report",9) as prog:
        data, caps, bills, tail, areas, grid = collect()
        prog.advance()
        for full,stem,draws in [(True,"results",[overview,access,scores,checks,circuit]),(False,"circuit",[circuit])]:
            pdf = OUT/(stem+".pdf")
            c = Canvas(str(pdf),pagesize=(W,H),invariant=1)
            c.setTitle("广义 QDM  /  NATIVE-031  /  " + ("等预算学习曲线" if full else "训练线路"))
            for draw in draws:
                draw()
                prog.advance()
            c.save()
            pages = [p.extract_text() for p in PdfReader(pdf).pages]
            assert len(pages) == len(draws) and "查询逆" in pages[-1]
            if full:
                for n in WIDTHS:
                    for a in ALPHAS:
                        assert f"{areas[n,'local',a]:.4f}" in pages[0]
                        for m in MODES:
                            assert f"{end(n,a,m)['R']:.3f}" in pages[1]
                            assert f"{areas[n,m,a]:.5f}" in pages[2]
                assert f"{data['total_reads']:,}" in pages[3] and "+0.00008" in pages[3]
            for num,file in enumerate(["overview","readout"] if full else ["circuit"],1):
                subprocess.run(["pdftoppm","-r","144","-f",str(num),"-l",str(num),"-singlefile","-png",
                                str(pdf),str(OUT/file)],check=True)
            prog.advance()
