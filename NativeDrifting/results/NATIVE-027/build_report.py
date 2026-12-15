"""NATIVE-027. Build the report after frozen_field.py verify and precision.py.
Rendering helpers and original measurement circuit adapted from NATIVE-026.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import os
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from pypdf import PdfReader

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
RUN=ROOT/"runs/NATIVE-027/260a5cfc2b87fda8"
sys.path.insert(0,str(ROOT/"research"))
from curve_progress import Progress
ns=[5,6,7,8]


def read(p):
    return json.loads(p.read_bytes())


def digest(v):
    return hashlib.sha256(json.dumps(v,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()


status=read(RUN/"status.json")
s=read(RUN/"summary.json")
check=read(OUT/"sensitivity.json")
assert status["stage"]=="verified" and check["parent"]==status["signature"]==digest(read(RUN/"manifest.json"))
assert hashlib.sha256((RUN/"summary.json").read_bytes()).hexdigest()=="667bcdacca206d4ac29999f538fd640c5a01d0147ceae6dabb6f984aabc457ad"
assert s["decision"]=="supported" and s["replicated"]
rows=list(s["sizes"].values())


def partition():
    """Post-hoc tally of exactly zero four-vectors per independent batch readout."""
    tally={}
    per_teacher=[]
    for n in ns:
        counts=[[0,0,0,0] for _ in range(2)]
        for i in range(24):
            item=read(RUN/f"n{n:02}-t{i:03}.json")
            b=item["body"]
            assert item["sha256"]==digest(b) and b["key"]==[n,i] and b["signature"]==status["signature"]
            for k,v in enumerate(b["snapshots"]):
                nnz=0
                for block in v["blocks"]:
                    for p,q in block["finite"]:
                        counts[k][int(any(p))*2+int(any(q))]+=1
                        nnz+=int(any(p))
                successes=v["shifts"][0][0]
                assert nnz<=successes
                per_teacher.append(dict(n=n,teacher=i,stage=k,teacher_nonzero=nnz,
                                        teacher_shift_successes=successes))
        for vals,key in zip(counts,("early","late")):
            assert sum(vals)==1536
            assert vals[0]+vals[1]==round(s["sizes"][str(n)][key]["means"]["P_zero"][0]*1536)
        tally[str(n)]=counts
    late8=[v for v in per_teacher if v["n"]==8 and v["stage"]==1]
    assert sum(v["teacher_shift_successes"]<=8 for v in late8)==13
    assert sum(v["teacher_shift_successes"] for v in late8)==871
    assert max(v["teacher_shift_successes"] for v in late8)==582
    return tally,per_teacher


parts,per_teacher=partition()


def d(row,key,stage="late",mode="medians"):
    return row[stage][mode][key][0]


def interval(v,places=3,mul=1):
    return f"[{mul*v[1]:.{places}f}, {mul*v[2]:.{places}f}]"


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
    txt(R,30,f"NATIVE-027     /     {category}     /     {i:02d}",12,muted,True,"right")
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
    head(1,"主要发现","8 比特时，约三分之二的估计只剩学生排斥",
         "冻结已训练的模型，分别测量教师吸引和学生排斥。每个尺寸 24 组，每组固定 8 个位置、每个位置独立测 8 次。")
    txt(L,151,"在 3,355 万次训练读数的快照上，哪些方向还有信号？",18,ink,True)
    txt(R,151,"每行共 1,536 次估计",13,muted,False,"right")
    for x,col,v in [(140,green,"有教师项（含两侧均有）"),(415,orange,"只有学生排斥项"),(670,"#D8E2E9","两项都为零")]:
        rect(x,174,15,12,col,2)
        txt(x+22,185,v,14,muted)
    for j,n in enumerate(ns):
        y=206+j*45
        mid(84,y+21,f"{n} 比特",15,ink,True)
        z,q,p,both=parts[str(n)][1]
        x=139
        for count,col in [(p+both,green),(q,orange),(z,"#D8E2E9")]:
            width=count*802/1536
            rect(x,y,width,31,col)
            if width>64:
                mid(x+width/2,y+21,f"{count/1536:.1%}",14,ink if col=="#D8E2E9" else white,True)
            x+=width
    txt(L,400,"8 比特的 1,536 次估计中，252 次有教师项，1,003 次只有排斥项，281 次两项都为零。",15,ink,True)
    txt(L,424,"零指当前四维梯度恰好为零。这是冻结参数后的重测结果，不代表训练时 Adam 的实际位移为零。",14,muted)
    txt(L,460,"即使从模拟器估计平均方向，教师吸引也相对变弱",18,ink,True)
    cells=[]
    for n,r in zip(ns,rows):
        v=r["late"]["medians"]["ratio"]
        cells.append([n,f"{d(r,'ratio','early'):.3f}",f"{v[0]:.3f}",interval(v),f"{d(r,'cancel'):.3f}"])
    table(474,["比特","839 万次时吸引/排斥","3,355 万次时吸引/排斥","末档比值 95% 区间","末档方向相消系数"],
          [81,218,218,195,186],cells,rowh=26,fsize=13)
    note(618,"末档吸引与排斥的强度比从 6 比特的 1.252 降至 8 比特的 0.246，降到原来的 19.6%。",
         "末档 8 比特相消系数接近零。两侧同时很强、相互抵消的解释缺少支持。强度比和相消系数均取 24 组中位数。")


def signals():
    head(2,"信号与噪声","教师侧移位成功率下降，净方向也受到噪声影响",
         "每个位置用 8 个冻结查询。每个查询的每一侧收集 4 个接受事件，每个事件正负移位各测 4 次。")
    txt(L,148,"移位测量成功率和原始梯度为零的比例",18,ink,True)
    cells=[]
    for n,r in zip(ns,rows):
        for k,stage in enumerate(("early","late")):
            v=r[stage]["means"]
            cells.append([n,["839 万","3,355 万"][k]]+[f"{v[z][0]:.2%}" for z in
                        ("P_shift","Q_shift","P_zero","Q_zero","net_zero")]+[interval(v["P_zero"],1,100)])
    table(164,["比特","训练读数","教师成功","学生成功","教师零值","学生零值","净值为零","教师零值区间 (%)"],
          [65,114,110,110,110,110,104,175],cells,rowh=25,fsize=13)
    txt(L,411,"成功率以全部移位读数为分母。零值比例以梯度估计为分母。8 比特末档的教师侧每 100 次估计约有 84 次为零。",13.5,muted)
    txt(L,449,"末档的信号功率与噪声功率之比",18,ink,True)
    cells=[]
    for n,r in zip(ns,rows):
        z=r["late"]
        v=z["net_snr_signal"]
        cells.append([n]+[f"{z[k+'_snr_signal'][0]:.4f}" for k in ["P","Q","net"]]+
                     [interval(v,4),f"{z['net_snr_power'][0]:.4f}",f"{z['means']['net_agree'][0]:.1%}"])
    table(462,["比特","教师","学生","净方向","净方向 95% 区间","参考功率/噪声","净方向同向率"],
          [73,104,104,110,201,156,150],cells,rowh=25,fsize=13)
    txt(L,609,"净方向为教师项减学生项。每批用均值模长平方减去样本协方差迹的 1/8，保留负值。汇总后除以平均协方差迹。",13.5,muted)
    txt(L,633,"参考列用独立样本的模拟器参考方向计算功率。同向率统计单次梯度与参考内积为正的比例，分母包含零值。",13.5,muted)
    txt(L,662,"8 比特的净信噪比估计区间跨零。只凭噪声大小无法判断增加测量次数能否恢复学习。",15,green,True)


def panel():
    head(3,"独立复评","8 比特的分数下降，主要来自生成样本变得更分散",
         "两份新面板分别抽取 128 个目标样本和 128 个生成样本。两档复用同一套随机输入，比较同一教师对应的变化。")
    txt(L,149,"从 839 万到 3,355 万次测量",18,ink,True)
    cells=[]
    for n,r in zip(ns,rows):
        a,b=[r[x]["means"] for x in ("early","late")]
        cells.append([n,f"{a['T'][0]:.4f}",f"{b['T'][0]:.4f}",f"{a['B'][0]:.5f}",f"{b['B'][0]:.5f}",
                      f"{a['C'][0]:.5f}",f"{b['C'][0]:.5f}",f"{r['paired']['C']['down']}/24"])
    table(164,["比特","前 T","后 T","前 B","后 B","前 C","后 C","C 下降组数"],
          [82,100,100,120,120,120,120,136],cells,rowh=30,fsize=13.5)
    txt(L,340,"T = (A + B − 2C) / b。A 是目标内部相似度，B 是生成样本内部相似度，C 是两组之间的平均相似度。",14,muted)
    txt(L,365,"同一面板下 A 和错配基准 b 固定。8 比特的 B 大幅减小，23/24 组 C 也在减小。6 比特 24 组的 C 均上升。",14,muted)
    txt(L,406,"沿模拟器参考净方向移动一小步，会怎样？",18,ink,True)
    txt(R,406,"一阶变化量乘以一百万",13,muted,False,"right")
    cells=[]
    for n,r in zip(ns,rows):
        a=r["late"]["medians"]
        cells.append([n,f"{a['net_C'][0]*1e6:.4f}",interval(a["net_C"],4,1e6),
                      f"{a['net_negT'][0]*1e6:.3f}",interval(a["net_negT"],3,1e6)])
    table(423,["比特","C 的局部增量","增量 95% 区间","T 的局部降幅","降幅 95% 区间"],
          [85,155,243,161,254],cells,rowh=27,fsize=13.5)
    txt(L,582,"取末档 24 组的中位数。对 2,048 组三元样本计算解析导数，与参考净方向做内积。局部增量和降幅均以正值为好。",13.5,muted)
    note(613,"8 比特的 T 局部降幅为正，但 C 增量的区间跨零。分数改善不能单独说明模型正接近目标。",
         "这个方向诊断没有应用历史动量和自适应步长。不能把一阶变化当作实际重训结果，也无法据此推出总成本的增长阶。")


def audit_page():
    head(4,"稳健性与开销","把模拟器参考样本量扩大 8 倍，主结果保持稳定",
         "每个位置把两份参考四维向量求平均，汇总 8 个位置的均方根范数，再计算教师侧 P 与学生侧 Q 的比值。")
    txt(L,149,"主要比较    /    8 比特相对于 6 比特的末档强度比",18,ink,True)
    z=check["terminal"]
    cells=[["预登记","2 × 256",f"{d(rows[1],'ratio'):.4f}",f"{d(rows[3],'ratio'):.4f}",f"{s['ratio'][0]:.1%}",interval(s["ratio"],1,100)],
           ["事后复算","2 × 2,048",f"{z['6']['ratio']:.4f}",f"{z['8']['ratio']:.4f}",f"{check['ratio'][0]:.1%}",interval(check["ratio"],1,100)]]
    table(168,["分析","每查询每侧","6 比特 P/Q","8 比特 P/Q","8 比特 / 6 比特","95% 区间 (%)"],
          [115,153,143,143,150,194],cells,rowh=30)
    txt(L,283,"预设支持条件为点估计 ≤ 25%、区间上界低于 100%，且两份参考分别比较也下降。两份单独估计为 12.8% 和 17.4%。",13.5,muted,limit=898)
    txt(L,307,"三项均满足。区间包含 25%，因此衰减幅度仍有不确定性。区间按教师整体重抽 4,000 次，跨档配对，跨宽度独立。",13.5,muted)
    txt(L,331,"8 比特学生侧两批参考的一致性均值从 0.473 升至 0.868。加样复算只检查数值稳定性，仍用原教师与原查询。",13.5,muted)
    txt(L,356,"相消系数 = 2 Σ(P·Q) / Σ(||P||² + ||Q||²)。一致性用同一公式比较两份独立参考。越接近 1，做差后剩下的相对量越少。",13,muted)
    txt(L,399,"96 个模型、192 个快照，共 12,288 次冻结梯度估计",18,ink,True)
    a=s["budget"]
    cells=[[f"{a[k]:,}" for k in ("teacher","student","inverse","rejected","max_replay")]+
           [f"{sum(a[k] for k in ('teacher_cx','student_cx','bell_cx')):,}"]]
    table(414,["教师正向","学生正向","总读数与逆执行","拒绝次数","重放峰值","逻辑 CX 总数"],
          [148,148,175,139,114,174],cells,rowh=31)
    txt(L,502,"两侧分别使用 2,492,978 和 2,363,549 个事件。无超限弃用。精确重叠只用于模拟读出和隔离评分，全部为模拟实验。",13.5,muted,limit=898)
    txt(L,527,"参考方向用 exp(2(F−1)) 作权重，对正负移位成功概率之差取加权平均，再乘查询特征并求批平均。",13.5,muted)
    txt(L,551,"参考、导数与评分样本另计，无实机读数。未追加训练。有限测量和参考使用独立随机流，参考不参与训练。",13.5,muted)
    txt(L,575,"数据来自 026 的签名 f9ec915fb34c1726。独立面板只更换评分样本，冻结的是已有教师和学生，仍属开发证据。",13.5,muted)
    note(613,"结论适用于当前两层 Ising 教师、共享学生和全局 Bell 读出。",
         "原训练为逐位置 Adam，学习率 0.03。正式诊断结果见 summary.json，追加精度检查见 sensitivity.json。")


def gate(x,y,w,label,fill=soft,col=ink,h=37):
    rect(x,y-h/2,w,h,fill,4)
    mid(x+w/2,y+5,label,14,col,True,w-6)

def arrow(x,y,b):
    line(x,y,b,y,muted,1.4)
    line(b-6,y-4,b,y,muted,1.4)
    line(b-6,y+4,b,y,muted,1.4)

def circuit():
    head(5,"测量与推理","怎样拆开测量教师吸引和学生排斥？",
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
    txt(L,504,"本次固定每个门的位置、查询和模型，独立重抽事件与读数 8 次。分别保留两侧原始向量，再做差，不更新模型。",14,muted)
    line(L,524,R,524)
    txt(L,555,"3   冻结后的生成器如何制备输出",18,ink,True)
    for x,w,label in [(L,148,"抽三维噪声 z"),(223,182,"计算各门角度"),(434,292,"RX、RZ、相邻 RZZ，重复两层"),(755,189,"施加到新输入态")]:
        gate(x,593,w,label,"#E4EFFA",blue)
        if x!=755:
            arrow(x+w+3,593,x+w+25)
    txt(L,642,"学生每个门用 4 个系数。特征为 (1, x)/2，其中各分量 x = √2 cos(πz)。保留同一个 z 即可重放生成的过程。",14,muted)
    txt(L,667,"固定教师两层相同，每门有独立偏置和三路固定随机符号。学生两层独立可调，推理不再使用教师。",14,muted)



def build():
    global c
    with Progress("Report",11) as bar:
        for name,fn in [("results",[overview,signals,panel,audit_page,circuit]),("circuit",[circuit])]:
            c=Canvas(str(OUT/(name+".pdf")),pagesize=(W,H),invariant=True)
            c.setTitle("QDM 冻结梯度研究 · NATIVE-027")
            c.setAuthor("NativeDrifting")
            for f in fn:
                f()
                c.showPage()
                bar.advance()
            c.save()
        pages=[p.extract_text() for p in PdfReader(OUT/"results.pdf").pages]
        assert len(pages)==5 and pages[4]==PdfReader(OUT/"circuit.pdf").pages[0].extract_text()
        assert parts["8"][1]==[281,1003,38,214]
        assert "1,003" in pages[0] and f"{s['budget']['inverse']:,}" in pages[3]
        for n,r in zip(ns,rows):
            assert f"{d(r,'ratio'):.3f}" in pages[0]
            assert f"{d(r,'P_zero',mode='means'):.2%}" in pages[1]
            assert f"{d(r,'C',mode='means'):.5f}" in pages[2]
        (OUT/"zero_counts.json").write_text(json.dumps(dict(order=["both_zero","student_only","teacher_only","both_nonzero"],
            stages=["early","late"],counts=parts,per_teacher=per_teacher),indent=2)+"\n",encoding="utf8")
        bar.advance()
        for pg,name in [(1,"field"),(2,"noise"),(3,"alignment"),(5,"circuit")]:
            subprocess.run(["pdftoppm","-png","-scale-to","1980","-f",str(pg),"-l",str(pg),
                     "-singlefile","results.pdf",name],cwd=OUT,check=True)
            bar.advance()
    print("Verified PDF and tally of all 12,288 estimates.")


if __name__=="__main__":
    build()
