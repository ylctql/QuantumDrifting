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
RUN = ROOT/"runs/NATIVE-025/9c7091262fd5b130"
OLD = ROOT/"runs/NATIVE-023/8f53ac05fafcd185"
def read(path):
    return json.loads(path.read_bytes())

data=read(RUN/"summary.json")
spec=read(RUN/"manifest.json")["spec"]
ns=spec["sizes"]
ds=[data["by_panel"]["128"][str(n)] for n in ns]
cal=[data["calibration"][str(n)] for n in ns]
assert data["units"]==432 and not data["failed"]["T"]
arms="SRT"
keys=["p0","p25","p50","p75","p100","one"]
def total(k,t,panels=ds):
    return sum(v[k][t]["passed"] for v in panels)

def old_paths():
    """Exploratory assessment confined to recorded prefixes."""
    out={}
    def state(filename):
        obj=read(OLD/filename)
        canon=json.dumps(obj["body"],sort_keys=True,ensure_ascii=False,allow_nan=False).encode("utf8")
        assert hashlib.sha256(canon).hexdigest()==obj["sha256"]
        return obj["body"]["state"]
    for n,b in zip(ns,cal):
        out[str(n)]={}
        for method in ("qdm","ot"):
            bins=[0,0,0]
            ends=[]
            for i in range(24):
                name=f"n{n:02}-t{i:03}-"
                g=state(name+"diag.json")["spread"]
                trace=state(name+method+".json")["scores"]
                ok=[max(pair)*g/b["baseline"]<=spec["cut"] for pair in trace]
                hit=any(a and y for a,y in zip(ok,ok[1:]))
                bins[0 if hit else 1 if len(trace)==15 else 2]+=1
                ends.append(sum(trace[-1])/2*g/b["baseline"])
            assert abs(sum(ends)/24-b[method]["T"]["mean"]) < 1e-9
            out[str(n)][method]=dict(confirmed=bins[0],full_miss=bins[1],unknown=bins[2],mean=sum(ends)/24)
    (OUT/"old_prefix.json").write_text(json.dumps(out,indent=2),encoding="utf8")
    return out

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
    txt(R,30,f"NATIVE-025     /     {category}     /     {i:02d}",12,muted,True,"right")
    line(L,42,R,42)
    txt(L,81,title,28,ink,True,limit=R-L)
    txt(L,111,subtitle,16,muted,limit=R-L)
    line(L,692,R,692)
    txt(L,715,"精确模拟评分    /    两层随机 Ising 过程    /    每个尺寸 48 对独立教师",12,muted)
    txt(R,715,f"同族独立检验    ·    {RUN.name}",12,muted,False,"right")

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
    head(1,"核心结果","用同规模的典型错配校准后，错误目标不再轻易过关",
         "把不同教师的样本混进去，检验分数能否反映掺错比例。用旧数据设计和校准，图中结果来自另外 432 对教师。")
    txt(L,153,"完全换成另一位教师，分数会随比特数增大而虚假降低吗？",18,ink,True)
    for x,col,label in [(L,orange,"旧分数 S"),(518,green,"校准分数 T")]:
        txt(x,188,label,16,col,True)
        txt(x+420,188,"平均误差，越低越容易通过",12,muted,False,"right")
        k="S" if col==orange else "T"
        def yval(v):
            return 381-v*147
        rect(x+36,yval(.1),388,14.7,mint)
        for v in [0,.1,.5,1]:
            y=yval(v)
            line(x+36,y,x+424,y,green if v==.1 else rule,1,v!=0)
            if v:
                txt(x+30,y+4,f"{v:.1f}",12,green if v==.1 else muted,False,"right")
        xs=[x+49+36*(n-2) for n in ns]
        pts=[(px,yval(d["p100"][k]["mean"])) for px,d in zip(xs,ds)]
        for (a,b),(u,v) in zip(pts,pts[1:]):
            line(a,b,u,v,col,2.6)
        for i,((px,py),n,d) in enumerate(zip(pts,ns,ds)):
            dot(px,py,4,col)
            mid(px,401,n,13,ink)
            if i in (0,4,7,8):
                mid(px+8*(i==0),py-13,f"{d['p100'][k]['mean']:.3f}",13,col,True)
        mid(x+225,422,"量子比特数",13,muted)
    txt(L,454,"绿色阴影为通过区。12 比特完全错配时，旧分数放过 48/48 组，校准分数放过 0/48 组。",15,ink,True)
    txt(L,493,"分数不超过 0.10 的组数",18,ink,True)
    txt(R,493,"每列 432 组，正确目标应通过，后三列应尽量拒绝",13,muted,False,"right")
    ks=["p0","p50","p100","one"]
    cells=[[label]+[total(k,t) for k in ks] for t,label in [("S","旧分数 S"),("T","校准分数 T")]]
    marks=[[j+1 for j,k in enumerate(ks) if total(k,t)==(max if j==0 else min)(total(k,r) for r in "ST")] for t in "ST"]
    table(510,["指标","正确目标","掺错一半","完全错配","反复生成同一个样本"],[180,150,166,156,246],cells,marks,31,16)
    note(619,"把同一尺寸下两个不同教师的平均差异定为 1，完全相同的分布对应 0。",
         "每份评分各抽 128 个目标和 128 个候选样本，独立做两份，均通过才计数。0.10 是相对分布误差门槛。")

def detail():
    head(2,"已知比例检验","一半样本来自错误目标，预期分数约为 0.25",
         "给每个样本独立决定是否换成错误教师的输出。按掺错比例 p 分组，比较各个尺寸的平均分与 p²。")
    txt(L,153,"同一批保真度数据，比较三种归一化方法",18,ink,True)
    labels=["旧 S","相对 R","校准 T"]
    cells=[]; marks=[]
    for i,k in enumerate(keys[:5]):
        vals=[sum(r[k][t]["mean"] for r in ds)/len(ds) for t in arms]
        theo=(i/4)**2
        errors=[abs(v-theo) for v in vals]
        cells.append([f"{i*25}%",f"{theo:.4f}"]+[f"{v:.4f}" for v in vals]+[total(k,t) for t in arms])
        marks.append([2+j for j,v in enumerate(errors) if v==min(errors)])
    table(170,["掺错比例","参照 p²",*labels,"S 通过","R 通过","T 通过"],[120,110,112,112,112,110,110,112],cells,marks,29)
    txt(L,369,"粗体为九个尺寸合计均值最接近参照的项。每项通过数的分母为 432。判定以逐尺寸结果为准。",14,muted)
    txt(L,407,"逐尺寸检查主指标 T",18,ink,True)
    cells=[]
    for n,d in zip(ns,ds):
        b=d["p50"]["T"]; c0=d["p100"]["T"]
        cells.append([n,f"{b['mean']:.3f}  [{b['ci'][0]:.3f}, {b['ci'][1]:.3f}]",
                      f"{c0['mean']:.3f}  [{c0['ci'][0]:.3f}, {c0['ci'][1]:.3f}]",
                      *[d[k]["T"]["passed"] for k in ("p0","p50","p100")]])
    table(421,["比特","掺错一半，均值与区间","全错，均值与区间","正确通过","半错通过","全错通过"],
          [68,242,242,116,115,115],cells,rowh=22,fsize=13)
    txt(L,662,"分母为 48。固定校准表，按教师对重抽 4,000 次得到 95% 描述区间。12 比特有 0/48 次误过，Wilson 95% 上限约 7.4%。",13,muted)
    txt(L,683,"10 比特全错通过率 T 减 S 为 -72.9 个百分点，配对区间为 [-85.4, -60.4]。明细含每格配对区间及两种评分样本量。",13,muted)


def limits():
    head(3,"指标边界","分布错配比例与单门物理误差要分开解释",
         "在第一个输出比特上加同样的 RZ 偏转，使成对过程的不保真度固定为 10%。这里检查三种分数随尺寸的变化。")
    cells=[]
    for n,d,v in zip(ns,ds,cal):
        cells.append([n, *[f"{d['rz10'][t]['mean']:.3f}" for t in arms],
                      f"{v['baseline']:.6f}",*[f"{v[a]['T']['mean']:.3f}" for a in ("qdm","ot")]])
    txt(L,155,"独立教师的物理偏转检查",16,blue,True)
    txt(520,155,"校准单位与旧实验停止点的事后复算",16,muted,True)
    table(171,["比特","偏转 S","偏转 R","偏转 T","校准单位 b","旧 QDM 的 T","旧 OT 的 T"],
          [72,112,112,112,144,173,173],cells,rowh=28)
    txt(L,477,"R 对相同偏转的响应更稳定，但它在掺错实验中未通过全部尺寸检验。T 通过掺错检验，不保证物理误差等价。",14,muted)
    txt(L,502,"每份评分只取前 64 个样本，T 的正确通过数由 431 降为 398。保留两份独立的 128 样本评分。",14,muted)
    txt(L,543,"原来的训练有没有达到新标准？",18,ink,True)
    a=[sum(d[k]["full_miss"] for d in old.values()) for k in ("qdm","ot")]
    assert sum(d[k]["confirmed"] for d in old.values() for k in ("qdm","ot"))==0
    txt(L,572,f"旧实验 432 条已存轨迹中，QDM 有 {a[0]} 条、OT 有 {a[1]} 条跑到上限仍未连续两档通过 T。另有 {432-sum(a)} 条提前停止，后续表现未知。",14,ink)
    txt(L,597,"各方法停止时间不同，上表末两列只描述当时的误差，不能按该列给模型排名。校准与复算均使用旧开发教师。",14,muted)
    note(615,"两份面板均达标的条件保持不变，门槛的含义已经改变。",
         "后续比较应保存完整预算路径，另报固定预算下的分数。不同深度、教师族或更大的比特数都需单独校准。")

def flow():
    head(4,"评分线路","沿用全局过程重叠，只改变计算分数的方式",
         "把教师样本记为 P，生成样本记为 Q。先计算两组各自内部与两组之间的相似度，再统一计分。")
    txt(L,151,"全局 Bell 读出的等价线路",18,ink,True)
    txt(R,151,"本轮直接计算精确概率，未在设备上执行",14,orange,False,"right")
    for y,label in [(195,"系统  |0…0>"),(254,"参考  |0…0>")]:
        txt(L,y+5,label,14)
        line(149,y,908,y,ink)
    for x in (253,654):
        line(x,195,x,254,ink,1.5)
        dot(x,195,4.5,ink);dot(x,254,10,ink);dot(x,254,8.5,white)
        line(x-9,254,x+9,254,ink,1.3);line(x,245,x,263,ink,1.3)
    def gate(x,y,w,label,col=soft):
        rect(x,y-17,w,34,col,4)
        mid(x+w/2,y+5,label,14,ink,True)
    for x in (177,690):
        gate(x,195,46,"H")
    gate(309,195,116,"过程 U",mint)
    gate(462,195,143,"过程 V 的逆",mint)
    for y in (195,254):
        gate(773,y,79,"Z 测量")
    rect(877,175,67,98,mint,3)
    mid(911,213,"全零",14,green,True);mid(911,238,"概率 F",14,green,True)
    txt(280,238,"F = |Tr(V†U)|² / 4ⁿ",14,ink,True)
    txt(439,238,"计算 PP、QQ、PQ 三张表",12,muted)
    txt(L,301,"若在硬件上复现，需要可执行相应逆过程。匿名教师只允许正向调用时，教师之间的内积需要另行设计测量。",14,muted)
    line(L,321,R,321)
    txt(L,355,"用同一套输入算出三个分数",18,ink,True)
    txt(L,383,"每一项相似度 k = 1 - √(1 - F)。目标内部均值为 A，候选内部为 B，跨组为 C。组内均去掉对角线。",15,ink)
    txt(L,409,"三种方法保留相同的差异 D = A + B - 2C。正确目标的总体 D 为零，有限样本可略低于零。",15,ink)
    table(428,["评分","分母","解释"],[185,303,410],
          [["原分数 S","目标内部独立样本的平均距离","组内距离接近 1 时，无法补偿 D 的缩小"],
           ["相对误差 R","A + B","抵消三项相似度共同缩小的倍数"],
           ["校准误差 T","同尺寸旧错配的平均 D","用固定的错配单位表示当前偏差"]],rowh=30,fsize=14)
    txt(L,577,"随机掺错 p 时，核均值偏移 p 倍，平方差变成 p² 倍。用独立的固定校准表归一化，群体平均分预期接近 p²。",14,ink)
    txt(L,603,"校准来自每尺寸 24 个旧循环错配对。新检验每尺寸 48 对教师、两份独立面板，另抽 4,096 对目标样本估计 S 的分母。",14,muted)
    txt(L,633,f"共 {data['base_events']:,} 个基础事件、{data['derived_events']:,} 个派生事件、{data['exact_overlaps']:,} 次精确重叠计算。无训练、逆执行、重放、拒绝或重试。",14,muted)
    txt(L,665,"检验依据为封存卡 NATIVE-025。来源为 calibration.json 与 summary.json，旧路径另存 old_prefix.json。",13,muted)

def export(name,funcs):
    global c
    c=Canvas(str(OUT/(name+".pdf")),pagesize=(W,H),invariant=True)
    c.setTitle("QDM 过程分布评分校准 · NATIVE-025")
    for fn in funcs:
        fn()
        c.showPage()
    c.save()

if __name__=="__main__":
    old=old_paths()
    export("results",[overview,detail,limits,flow])
    export("circuit",[flow])
    pages=[page.extract_text() for page in PdfReader(OUT/"results.pdf").pages]
    for d,v in zip(ds,cal):
        for k in ("p50","p100"):
            assert f"{d[k]['T']['mean']:.3f}" in pages[1]
        assert f"{v['baseline']:.6f}" in pages[2]
    assert "431" in pages[0] and "129,171,456" in pages[3]
    for source,name in [("results","metric"),("circuit","circuit")]:
        subprocess.run(["pdftoppm","-png","-scale-to","1980","-f","1","-l","1","-singlefile",source+".pdf",name],cwd=OUT,check=True)
    print("Verified 9 widths, two control profiles and old prefix means.")

