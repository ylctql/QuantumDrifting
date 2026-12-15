"""NATIVE-028. Rebuild only from verified aggregate tables with ReportLab + Poppler.
Run research/paired_qdm.py verify in the training environment first.
"""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from pypdf import PdfReader
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT/"research"))
from curve_progress import Progress

RUN = ROOT/"runs/NATIVE-028/0e8fe60f5902d5b8"
def read(path):
    return json.loads(path.read_bytes())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def rows(name):
    with (RUN/name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

s = read(RUN/"summary.json")
manifest = read(RUN/"manifest.json")
sig = hashlib.sha256(json.dumps(manifest, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
assert sig == s["signature"] == read(ROOT/"research/notes/NATIVE-028-resume.json")["signature"]
assert all(sha(ROOT/f)==v for f,v in manifest["files"].items())
assert s["split"]=="confirm" and s["paths"]==26880 and s["decision"]=="suite_equivalent"
for name, digest in {
    "comparison.csv":"4b31b59c148b182e577dff8441fd52ffb7a3a320407c63168ad271dccbf2f7e9",
    "primary-tasks-simultaneous.csv":"8a96e6a58334a2ddf36edd0ad834f94ed1de1f5d26446b977a63b35e67866f28",
    "resources.csv":"f5a31daaad4635479fbedafc672001d2c15cfeaa9edf18971e0f42ddb10f4de1",
    "summary.json":"fbcedf714e98597d699c0140f54e4cd9e4e5266c1f74f179f0b325c40ff3a470"
}.items():
    assert sha(RUN/name)==digest, name
spec=read(ROOT/"research/protocols/NATIVE-028.json")
lock=read(ROOT/spec["optimizer_lock"])["choice"]
caps=spec["caps"]
main=spec["primary"]
last=caps[-1]
margin=spec["margin"]
methods=("qdm","exp")
data={(r["section"],int(r["cap"]),r["group"],r["method"]):r for r in rows("comparison.csv")}
bills={(r["method"],r["cap"]):r for r in rows("resources.csv")}
ci={r["group"]:r for r in rows("primary-tasks-simultaneous.csv")}
labels={"bank-2q":"两比特四分支 Ising","bank-3q":"三比特四分支 Ising",
        "pauli-2q":"两比特相关 Pauli","pauli-4q":"四比特相关 Pauli",
        "phase-1q":"单比特连续相位","control-2q":"两比特连续 Ising",
        "control-4q":"四比特连续 Ising","mixed-2q":"两比特混合 XX/ZZ",
        "exchange-4q":"四比特交换演化","exchange-6q":"六比特交换演化"}
assert list(ci)==list(labels)

def measures(cap,group="suite",section="total"):
    q,m = [data[section,cap,group,k] for k in methods]
    a,b,d,lo,hi = map(float,[q["score"],m["score"],m["delta"],m["lower"],m["upper"]])
    assert abs((a-b)-d)<1e-12 and lo<d<hi
    return a,b,d,lo,hi

def meanbill(rule,cap,field):
    b=bills[rule,str(cap)]
    return int(b[field])/int(b["paths"])

def winners(a,b,offset=1):
    return {offset+i for i,v in enumerate([a,b]) if v==min(a,b)}

def delta(v,n=5):
    return f"{v:+.{n}f}".replace("-","−")

def interval(lo,hi):
    return f"[{delta(lo)}, {delta(hi)}]"

families=["bank","pauli","phase","control","mixed","exchange"]
for cap in caps:
    for i in (0,1,2):
        assert abs(sum(measures(cap,f)[i] for f in families)/6-measures(cap)[i])<1e-12
assert sum(int(bills[m,str(last)]["total"]) for m in methods)==s["total_reads"]
assert all(abs(measures(main,k)[2]-float(r["delta"]))<1e-12 for k,r in ci.items())
assert sum(float(r["lower"])>margin for r in ci.values())==2
assert sum(float(r["upper"])<0 for r in ci.values())==5
assert sum(float(r["lower"])>0 for r in ci.values())==4
assert 0 < measures(main)[3] < measures(main)[4] < margin
assert sum(measures(last,k)[2]<0 for k in labels)==8
share = measures(last,"phase")[2]/(6*measures(last)[2])
assert .66<share<.67

W,H=1040,760
L,R=44,996
ink,muted,linecol,soft="#142F44","#485F70","#CFDCE3","#F1F5F7"
qcol,mcol,white,shade="#006E68","#AB451D","#FFFFFF","#EAF1F5"
mint,sand="#DFF2ED","#FDEEE5"
for face,file in [("regular","msyh.ttc"),("bold","msyhbd.ttc")]:
    pdfmetrics.registerFont(TTFont(face,str(Path(os.environ["WINDIR"])/"Fonts"/file)))

def text(x,y,t,sz=15,col=ink,b=False,align="left",limit=0):
    font="bold" if b else "regular"
    t=str(t)
    width=pdfmetrics.stringWidth(t,font,sz)
    if limit and width>limit:
        assert width<1.12*limit,(t,width,limit)
        sz*=limit/width
        width=limit
    x-=width*dict(left=0,center=.5,right=1)[align]
    assert 0<=x and x+width<W and 0<y<H,(t,x,width)
    for ch in t:
        assert ord(ch) in pdfmetrics.getFont(font).face.charWidths,(t,ch)
    c.setFillColor(HexColor(col))
    c.setFont(font,sz)
    c.drawString(x,H-y,t)

def mid(x,y,t,sz=15,col=ink,b=False,limit=0):
    text(x,y,t,sz,col,b,"center",limit)

def right(x,y,t,sz=15,col=ink,b=False,limit=0):
    text(x,y,t,sz,col,b,"right",limit)

def line(x,y,x2,y2,col=linecol,w=1,dash=False):
    c.setStrokeColor(HexColor(col))
    c.setLineWidth(w)
    c.setDash([4,4] if dash else [])
    c.line(x,H-y,x2,H-y2)
    c.setDash([])

def rect(x,y,w,h,col,r=0):
    c.setFillColor(HexColor(col))
    c.roundRect(x,H-y-h,w,h,r,fill=1,stroke=0)

def dot(x,y,r,col):
    c.setFillColor(HexColor(col))
    c.circle(x,H-y,r,fill=1,stroke=0)

def header(i,tag,title,sub):
    text(L,30,"QDM    /    同指数核 MMD",13,qcol,True)
    right(R,30,f"NATIVE-028     /     {tag}      {i:02d} / 05",13,muted,True)
    line(L,44,R,44)
    text(L,85,title,29,ink,True,limit=R-L)
    text(L,116,sub,16,muted,limit=R-L)
    line(L,718,R,718)
    text(L,741,"独立教师确认    /    有限测量模拟    /    6 族 10 项任务    /    3,360 位教师    /    26,880 条训练轨迹",12,muted)
    right(R,741,f"2026-12-13     ·     {RUN.name}",12,muted)

def table(top,headers,widths,items,bold=None,h=32,sz=14,focus=None):
    assert sum(widths)==R-L,sum(widths)
    for i,vals in enumerate([headers]+items):
        y=top+h*i
        rect(L,y,R-L,h,ink if i==0 else mint if i-1==focus else (soft if i%2==0 else white))
        x=L
        for j,(val,w) in enumerate(zip(vals,widths,strict=True)):
            on=bool(i and bold and j in bold[i-1])
            col=white if not i else ink
            mid(x+w/2,y+h/2+sz*.35,val,sz if i else sz-.25,col,not i or on,w-9)
            x+=w
    y=top+h*(len(items)+1)
    line(L,y,R,y)
    return y

def note(y,title,body):
    rect(L,y,R-L,66,soft)
    rect(L,y,4,66,qcol)
    text(L+16,y+25,title,16,ink,True,limit=R-L-32)
    text(L+16,y+50,body,14,muted,limit=R-L-32)

def tasks():
    header(1,"主结果","两种方法的平均误差几乎相同，逐项差距却很明显",
           "每条训练用 262,144 次测量。误差 S 越低越好，粗体为同一行较低的均值。每项用 336 位新教师配对比较。")
    a,b,d,lo,hi=measures(main)
    rect(L,136,R-L,59,shade)
    text(58,172,"六族等权平均",16,ink,True)
    text(226,172,f"QDM  {a:.5f}",18,qcol,True)
    text(404,172,f"MMD  {b:.5f}",18,mcol,True)
    right(981,172,f"差值 {delta(d)}    95% 区间 {interval(lo,hi)}",15,ink,True)
    text(49,229,"任务",15,ink,True)
    for x,t,col in [(269,"QDM",qcol),(365,"MMD",mcol),(463,"差值",ink)]:
        mid(x,229,t,15,col,True)
    xaxis=lambda v:758+4640*v
    mid(638,228,"QDM 误差较低",15,qcol,True)
    mid(877,228,"MMD 误差较低",15,mcol,True)
    top=244
    end=top+340
    rect(xaxis(-margin),top,xaxis(margin)-xaxis(-margin),340,shade)
    for v in [-.04,-.02,0,.02,.04]:
        x=xaxis(v)
        line(x,top,x,end,muted if not v else "#A5BBC8",1.4 if not v else .8,bool(v))
        mid(x,end+20,delta(v,2) if v else "0",13,muted,bool(not v))
    for i,k in enumerate(sorted(labels,key=lambda k:measures(main,k)[2])):
        y=top+17+i*34
        a,b,d,_,_=measures(main,k)
        lo,hi=map(float,(ci[k]["lower"],ci[k]["upper"]))
        col=qcol if hi<0 else mcol if lo>0 else muted
        line(L,y-17,519,y-17)
        text(49,y+5,labels[k],15,ink,False,limit=184)
        mid(269,y+5,f"{a:.5f}",15,ink,a<=b)
        mid(365,y+5,f"{b:.5f}",15,ink,b<=a)
        mid(463,y+5,delta(d),15,col,True)
        line(xaxis(lo),y,xaxis(hi),y,col,2)
        for v in (lo,hi):
            line(xaxis(v),y-4,xaxis(v),y+4,col,1.4)
        dot(xaxis(d),y,4.8,col)
    line(L,end,R,end)
    text(L,628,"差值 = QDM − MMD。横线为十项同时 95% 区间。灰带标出总体实用等效范围 ±0.02，逐项只作参照。",14,muted)
    note(641,"平均差值的整个区间都在 ±0.02 内，达到预先约定的总体等效标准。",
         "QDM 在连续相位等任务中误差较低。两比特相关 Pauli、六比特交换演化上，MMD 的误差低了 0.032 和 0.036。")

def budgets():
    header(2,"预算变化","测量增加到约 52 万次和 105 万次时，QDM 的平均误差更低",
           "六个预算点取自同一批训练。浅绿色标出预先指定的主比较点，其他预算只用来描述趋势。")
    text(L,159,"两种方法的误差都在下降",17,ink,True)
    text(555,159,"平均差值随预算改变方向",17,ink,True)
    for x,t,col in [(354,"QDM",qcol),(439,"MMD",mcol)]:
        line(x-15,154,x+1,154,col,2.5)
        text(x+6,159,t,13,col,True)
    right(R,159,"正值有利于 MMD",13,muted)
    for start,w,low,high,step,ticks,mode in [(99,392,.2,.34,.035,5,0),(593,382,-.012,.012,.006,5,1)]:
        xx=lambda cap:start+w*math.log2(cap/caps[0])/4
        yy=lambda v:188+169*(high-v)/(high-low)
        rect(xx(main)-15,185,30,176,mint)
        for j in range(ticks):
            v=low+j*step
            line(start,yy(v),start+w,yy(v),muted if abs(v)<1e-8 else linecol)
            right(start-8,yy(v)+4,f"{v:.3f}" if not mode else ("0" if abs(v)<1e-8 else delta(v,3)),12,muted)
        for cap in caps:
            mid(xx(cap),380,f"{cap/10000:.1f}",12,ink,cap==main)
        mid(start+w/2,403,"总测量次数（万，对数刻度）",13,muted)
        for m in ([0,1] if mode==0 else [2]):
            points=[(xx(v),yy(measures(v)[m])) for v in caps]
            for (x,y),(u,z) in zip(points,points[1:]):
                line(x,y,u,z,(qcol,mcol,ink)[m],2.2)
            for v,(x,y) in zip(caps,points):
                if mode:
                    *_,d,lo,hi=measures(v)
                    line(x,yy(lo),x,yy(hi),ink,2)
                    for t in (lo,hi): line(x-4,yy(t),x+4,yy(t),ink,1)
                col=(qcol,mcol)[m] if not mode else (qcol if d<0 else mcol)
                if m==1:
                    rect(x-3.5,y-3.5,7,7,col)
                else:
                    dot(x,y,4,col)
    items=[];bold=[]
    for v in caps:
        a,b,d,lo,hi=measures(v)
        items.append([f"{v:,}",f"{a:.5f}",f"{b:.5f}",delta(d),interval(lo,hi),
                      *[f"{meanbill(m,v,'updates'):,.1f}" for m in methods]])
        bold.append(winners(a,b))
    table(422,["总测量次数","QDM 误差","MMD 误差","差值","配对 95% 区间","QDM 更新数","MMD 更新数"],
          [125,117,117,100,233,130,130],items,bold,h=29,focus=3)
    note(641,f"最高预算下，QDM 的平均误差比 MMD 低 {-measures(last)[2]/measures(last)[1]:.1%}，绝对差仍小于 0.02。",
         "每条轨迹的更新数取平均。右图误差线为逐档区间。相邻档之间没有观测点，无法从连线确定精确的反超预算。")

def shifts():
    header(3,"任务差异","连续相位贡献了最高预算下约三分之二的平均优势",
           "下表比较最早保存的一档和最高档，粗体是每个预算下较低的误差。右侧列出两种容量下各方法的学习率日程。")
    text(L,154,"每项 336 位教师，每位教师每种方法各 4 条轨迹",16,ink,True)
    right(R,154,"初始权重相同，未单独评估零测量时的误差",14,muted)
    items=[];bold=[]
    for i,k in enumerate(labels):
        a,b=measures(caps[0],k)[:2]
        u,v,d,*_=measures(last,k)
        rates=[" / ".join("ABCD"[lock[f"{m}-{i}-{kk}"]["candidate"]] for kk in (4,8)) for m in methods]
        items.append([labels[k],f"{a:.5f}",f"{b:.5f}",f"{u:.5f}",f"{v:.5f}",delta(d),*rates])
        bold.append(winners(a,b)|winners(u,v,3))
    mid(348,187,"65,536 次",14,muted,True)
    mid(607,187,"1,048,576 次",14,muted,True)
    mid(887,187,"日程  K=4 / K=8",14,muted,True)
    table(198,["任务","QDM","MMD","QDM","MMD","差值","QDM","MMD"],
          [200,105,105,108,108,106,110,110],items,bold,h=30,sz=14,focus=4)
    text(L,553,"A 和 B 的起始学习率为 0.03，C 和 D 为 0.15。A、C 保持不变，B、D 在超过 65,536 次读数后降至原值的 1/4。",14,muted,limit=R-L)
    text(L,578,"四种日程由前期开发教师选定，确认时不再改动。K 是每个门角的特征数。每条轨迹从配对的随机初值开始。",14,muted)
    text(L,611,"在主档，K=4 时 QDM 平均低 0.00365，K=8 时 MMD 平均低 0.00613。两项差距都较小。",15,ink,True)
    note(641,f"最高档有 8 项任务的 QDM 平均误差更低。单比特连续相位一项占六族净差的 {share:.1%}。",
         "按六族等权分解，连续相位的差值除以 6 约为 −0.00594。其余五族单独等权，QDM 平均仅低 0.00364。此为事后拆分。")

def cost():
    ratio=meanbill("exp",main,"updates")/meanbill("qdm",main,"updates")
    header(4,"资源与判据",f"同样的测量预算，MMD 完成的更新约为 QDM 的 {ratio:.2f} 倍",
           "QDM 遇到筛选失败会补抽，MMD 直接把该次贡献记为零。两者学习率日程也可能不同，无法单独归因于更新次数。")
    text(L,155,"每条训练平均用了多少资源？",17,ink,True)
    right(R,155,"每种方法 13,440 条轨迹，按任务等量汇总",14,muted)
    items=[]
    for cap,tag in [(main,"主档"),(last,"最高档"),("teacher","限教师调用")]:
        for m,title in zip(methods,["QDM","MMD"]):
            items.append([tag,title,*[f"{meanbill(m,cap,k):,.1f}" for k in
                                      ["total","teacher","student","teacher_handles","rejected","updates"]]])
    table(172,["预算口径","方法","总读数","教师正向","学生正向","新教师事件","拒绝事件","完整更新"],
          [110,80,138,130,124,124,130,116],items,h=32,sz=14)
    a,b,d,_,_=measures(65536,"suite","teacher")
    text(L,422,f"只限制教师调用不超过 65,536 次时，QDM 误差为 {a:.5f}，MMD 为 {b:.5f}。此时两法总读数不同。",14,muted)
    text(L,448,"每个读数还需一次学生逆线路。主档平均未提交尾批分别为 474.4 和 164.0 次读数，均已计费。",14,muted)
    text(L,474,"全程单事件使用峰值分别为 22 和 21 次，上限为 128。交换演化的教师 CX 门数未知，不能比较完整门成本。",14,muted)
    line(L,494,R,494)
    text(L,524,"怎样判断差距是否值得在意？",17,ink,True)
    text(L,551,"S 是归一化能量误差。两份独立评分面板分别抽取教师和学生样本各 1,024 个，四比特连续 Ising 各 512 个。",14,muted,limit=R-L)
    text(L,576,"分别平均两个面板、两次训练和两种容量后，以教师为独立单位配对。同族各尺寸等权，六族再等权，使用 335 自由度的 t 区间。",14,muted,limit=R-L)
    text(L,601,"主档差值的 95% 区间完全落入 ±0.02 即为总体实用等效。判定实用胜出要求区间越过相应界限且至少四族同方向。",14,muted,limit=R-L)
    text(L,626,"十项同时区间按 Bonferroni 校正。五项明确偏向 QDM，四项偏向 MMD，混合 XX/ZZ 一项的区间跨过零。",14,muted)
    note(641,f"累计 {s['total_reads']:,} 次模拟训练读数。另做 {s['paired_panel_scores']:,} 次双面板评分。",
         "精确模拟值仅供设备出样和留出评分。前 320 份收据核验后迁入，整轮只计一次。计时、自检和旧开发样本均已排除。")

def gate(x,y,w,t,bg=shade,fg=ink):
    rect(x,y-19,w,38,bg,4)
    mid(x+w/2,y+5,t,14,fg,True,w-8)

def arrow(x,y,u):
    line(x,y,u,y,muted,1.2)
    for dy in (-4,4):
        line(u-6,y+dy,u,y,muted,1.2)

def circuit():
    header(5,"训练与推理","两种方法使用同一条测量线路，筛选失败后的处理不同",
           "教师只允许匿名正向调用，可付费重放同一事件。每次读数重新制备系统和参考寄存器，学生允许执行逆线路。")
    text(L,156,"1    用全局 Bell 测量估计过程重叠",17,ink,True)
    for y,label in [(201,"系统  |0…0>"),(269,"参考  |0…0>")]:
        text(L,y+5,label,14)
        line(150,y,955,y,ink,1.2)
    for x in [246,676]:
        line(x,201,x,269,ink,1.5)
        dot(x,201,4.5,ink)
        dot(x,269,10,ink)
        dot(x,269,8.5,white)
        line(x-9,269,x+9,269,ink,1.2)
        line(x,260,x,278,ink,1.2)
    for x in (164,713):
        gate(x,201,42,"H")
    gate(283,201,181,"教师或冻结学生 U",mint,qcol)
    gate(484,201,156,"查询逆线路 V†")
    for y in (201,269): gate(792,y,81,"Z 测量")
    rect(901,181,95,108,ink,4)
    mid(948,218,"全零记 1",15,white,True)
    mid(948,257,"其余记 0",15,white,True)
    text(282,249,"源 U 和查询 V 作用于全部 n 个系统比特。",13,muted)
    text(L,313,"每对比特并行执行 H 和受控非门，再反向解码。所有位都为零的概率为 |Tr(V†U)|² / 4ⁿ，每次读数使用 2n 个 Bell 测试 CX 门。",14,muted,limit=R-L)
    line(L,332,R,332)
    text(L,363,"2    固定 8 个查询，在教师和冻结学生两侧分别筛选",17,ink,True)
    text(L,391,"对每个候选事件抽 N ~ Poisson(2)。N 次检验全成功才接受，N = 0 直接通过，N + 8 超过 128 则弃用。",14,muted)
    for y,method,detail,bg,fg in [(428,"QDM","每个查询每侧收满 4 个接受事件。未通过就补抽，每侧共收满 32 个。",mint,qcol),
                                (475,"MMD","每个查询每侧只提议 4 次。未通过记零且不补抽，每侧共提议 32 次。",sand,mcol)]:
        gate(L,y,108,method,bg,fg)
        text(176,y+5,detail,15,ink)
    text(L,522,"对通过的事件，把一个门角正负各移动 π/2，每个方向测 4 次。每个查询把四项成功数差相加再除以 16。",14,muted)
    text(L,547,"教师侧减去学生侧，乘以相应特征，在 8 个查询上求平均，交给 Adam 更新该门的共享参数。",14,muted)
    line(L,567,R,567)
    text(L,598,"3    训练后只用学生线路生成随机过程",17,ink,True)
    for x,w,t in [(L,160,"抽三维均匀噪声 z"),(234,194,"K 个特征映射为门角"),(458,300,"两层 RX、RZ 和相邻 RZZ"),(788,208,"作用于新输入态")]:
        gate(x,638,w,t,mint,qcol)
        if x!=788:arrow(x+w+3,638,x+w+26)
    text(L,686,"保留同一个 z 即可重放同一过程。每次部署用 4(n−1) 个 CX 门，无需调用教师。测量结果来自经典模拟。",14,muted)

def build():
    global c
    pages=[tasks,budgets,shifts,cost,circuit]
    with Progress("Report + checks",12) as bar:
        for filename,items in [("results",pages),("circuit",[circuit])]:
            c=Canvas(str(OUT/(filename+".pdf")),pagesize=(W,H),invariant=True)
            c.setTitle("QDM 与同指数核 MMD 的独立教师确认" if filename=="results" else "QDM 与同指数核 MMD 的训练和推理线路")
            c.setAuthor("NativeDrifting")
            for fn in items:
                fn()
                c.showPage()
                bar.advance()
            c.save()
        texts=[p.extract_text() for p in PdfReader(OUT/"results.pdf").pages]
        assert len(texts)==5 and texts[4]==PdfReader(OUT/"circuit.pdf").pages[0].extract_text()
        for k in labels:
            for pg,v in [(0,main),(2,caps[0]),(2,last)]:
                for x in measures(v,k)[:2]:
                    assert f"{x:.5f}" in texts[pg]
        for v in caps:
            assert delta(measures(v)[2]) in texts[1]
        assert f"{s['total_reads']:,}" in texts[3] and "全零记 1" in texts[4]
        bar.advance()
        tmp=ROOT/"tmp/pdfs/NATIVE-028"
        tmp.mkdir(exist_ok=True,parents=True)
        for i,title in enumerate(["tasks","budgets","endpoints","resources","circuit"],1):
            path=(tmp if i in (3,4) else OUT)/title
            subprocess.run(["pdftoppm","-png","-scale-to","2080" if i not in (3,4) else "1248",
                            "-f",str(i),"-l",str(i),"-singlefile",str(OUT/"results.pdf"),str(path)],check=True)
            bar.advance()
    print("Checked five pages and all task scores.",flush=True)

if __name__=="__main__":
    build()
