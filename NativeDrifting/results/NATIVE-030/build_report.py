"""Rebuild NATIVE-030 from the three signed frozen diagnostics. No resampling of shots."""
from pathlib import Path
from statistics import mean, median
from random import Random
import subprocess
import sys

from pypdf import PdfReader
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT/"research"))
from curve_progress import Progress
from run import canonical, digest, read

RUN = ROOT/"runs/NATIVE-030/172bc22f47de8f25"
W, H = 620, 850
INK, BODY, MUTE = "#102C45", "#223E55", "#526D81"
TEAL, RUST, PALE, GRAY, RULE = "#006C65", "#A64825", "#E6F4F1", "#F1F5F8", "#CDDAE0"
FACES = ("reg", "bold")
for name, file in zip(FACES, ("msyh.ttc", "msyhbd.ttc")):
    pdfmetrics.registerFont(TTFont(name, "C:/Windows/Fonts/"+file))


def data():
    man = read(RUN/"manifest.json")
    sig = digest(canonical(man))
    summary = read(RUN/"summary.json")
    assert sig.startswith(RUN.name) and summary["signature"] == sig and summary["passed"]
    for p, sha in man["files"].items():
        assert digest((ROOT/p).read_bytes()) == sha, p
    result = {}
    for cell in read(ROOT/"research/protocols/NATIVE-030.json")["cells"]:
        record = read(RUN/("cell-"+cell["id"]+".json"))
        b = record["body"]
        assert digest(canonical(b)) == record["sha256"] and b["signature"] == sig
        assert b["cell"] == cell and b["passed"] and summary["cells"][cell["id"]]
        obs = b["observation"]
        assert obs["metrics"]["tech_ok"] and obs["metrics"]["recommend"]
        assert obs["resources"]["inverse"] == obs["metrics"]["reads"]
        result[cell["n"]] = obs
    return result


def series(n, j):
    return [t["arms"][j] for t in src[n]["teachers"]]


def price(arm):
    return (arm["P_bill"]["reads"]+arm["Q_bill"]["reads"])/32


def stats(n, j):
    rows = series(n, j)
    ok = sum(r["predicted_good"] for r in rows)
    freq = median(r["finite_good"]/32 for r in rows)
    a = src[n]["arms"][j]
    assert ok == a["expected_good"] and freq == a["median_finite"]
    return (ok, freq, median(price(r) for r in rows), a["C_cos"], a["negD_cos"],
            a["SNR_D_100k"])


def paired(n, j):
    diffs = [(a["finite_good"]-b["finite_good"])*100/32
             for a,b in zip(series(n,7),series(n,j))]
    rng = Random(3010313+n)
    reps = sorted(sum(rng.choices(diffs, k=8))/8 for _ in range(10000))
    return mean(diffs), reps[249], reps[9749]


def label(x, y, s, size=11, color=BODY, bold=False, align="left"):
    name = FACES[int(bool(bold))]
    width = pdfmetrics.stringWidth(s, name, size)
    if align == "center":
        x -= width/2
    if align == "right":
        x -= width
    assert x >= 12 and x+width < W-15, (s, width, x)
    c.setFont(name, size)
    c.setFillColor(HexColor(color))
    c.drawString(x, H-y, s)


def line(x,y,u,v,color=RULE,width=.75):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(width)
    c.line(x,H-y,u,H-v)


def box(x,y,w,h,fill):
    c.setFillColor(HexColor(fill))
    c.rect(x,H-y-h,w,h,fill=1,stroke=0)


def page(i, topic, title, intro):
    label(40,36,"NATIVE DRIFTING    /    030     +     2026.12.13",9,TEAL,True)
    label(580,36,topic,9,MUTE,False,"right")
    line(40,48,580,48)
    label(40,89,title,22,INK,True)
    label(40,116,intro,11.6,TEAL,True)
    line(40,801,580,801)
    label(40,821,"开发诊断    /    有限副本模拟与精确矩阵评分    /    "+RUN.name,8.6,MUTE)
    label(580,821,"读出线路" if name == "circuit" else f"0{i}   /   04",9,TEAL,True,"right")


def head(y, s):
    label(40,y,s,13,INK,True)


def note(y, lines, step=19, size=10.5):
    for i, txt in enumerate(lines):
        label(40, y+i*step, txt, size)


def header(y, pos, names):
    box(40,y-15,540,23,INK)
    for x,text in zip(pos,names):
        label(x,y,text,9.5,"#ffffff",True,"center")


def overview():
    page(1,"判断  /  教师方向与全局误差","广义 QDM 的局部中点通过冻结诊断",
         "两种规模均达到预设门槛。相对限域 α = 1，中点的双项达标率较低，每轮少用约 23% 的读数。")
    note(151,["当局部信号更容易测到时，更新是否仍对全局分布有利？在同一初值上，要求教师与学生的",
              "交叉相似度 C 上升，同时分布差异 D 下降。下图按教师统计两项一阶投影均为正的比例。"])
    head(215,"一次有限读数扫描同时满足两项条件的比例")
    for left,n in ((40,4),(318,6)):
        label(left,248,f"{n} 比特    /    8 位教师",10.5,MUTE,True)
        for t,(j,title) in enumerate(((1,"全局  ½"), (4,"均匀  ½"), (6,"限域  0"),(7,"限域  ½"),(8,"限域  1"))):
            y = 280+t*32
            val = stats(n,j)[1]
            tint = RUST if t == 0 else TEAL if j == 7 else "#63859B"
            label(left,y,title,10.2,INK,j==7)
            box(left+56,y-10,152,11,GRAY)
            box(left+56,y-10,152*val,11,tint)
            line(left+132,y-13,left+132,y+4,"#BCA36E",1.2)
            label(left+262,y,f"{val:.1%}",10.3,tint,True,"right")
    label(40,443,"各教师 32 次扫描的通过比例取中位数。竖线为 50%。每轮扫描的实际读数随方法变化。",9.6,MUTE)
    head(489,"按预登记标准判断限域移位、α = ½")
    pos = (87,191,319,432,535)
    header(520,pos,["规模","期望方向达标","有限读数中位数","每轮读数","比 α = 1 节省"])
    for i,n in enumerate([4,6]):
        y=554+32*i
        row=stats(n,7)
        save=1-median(price(a)/price(b) for a,b in zip(series(n,7),series(n,8)))
        for x,labeltext in zip(pos,[f"{n} 比特",f"{row[0]} / 8",f"{row[1]:.2%}",f"{row[2]:,.0f}",f"{save:.1%}"]):
            label(x,y,labeltext,11,INK,True,"center")
    line(40,600,580,600)
    note(627,["每个规模要求至少 6/8 位期望方向达标，且有限读数的教师中位数高于 50%。每轮读数取",
              "教师中位数，节省比例按同教师的实耗比计算。两项投影均须超过 1e-12。"])
    box(40,677,540,96,PALE)
    label(54,703,"下一步只做小规模等预算训练",12,TEAL,True)
    label(54,728,"固定同一局部核与限域移位，保留 α = 0、½、1。逐教师对齐总读数，再比较完整更新数。",10.3)
    label(54,749,"当前数据只支持初始方向可用。没有运行 Adam、测达标成本或证明消除贫瘠高原。",10.3)
    c.showPage()


def comparisons():
    page(2,"九组对照  /  各尺寸独立教师","局部读出更常指向师生相似度上升",
         "6 比特的中点从全局位换到局部位后，期望方向同时有利的教师由 1 位增至 7 位。")
    pos=(82,129,189,263,339,408,474,542)
    for n,y in ((4,153),(6,421)):
        head(y,f"{n} 比特     /     {6*n-2} 个门位置")
        header(y+27,pos,["读出","α","期望达标","有限达标","每轮读数","cos C","cos(−D)","信噪比"])
        rows=[stats(n,j) for j in range(9)]
        winners = [min(r[t] for r in rows) if t==2 else max(r[t] for r in rows) for t in range(6)]
        for j,r in enumerate(rows):
            dy=y+53+21*j
            if j==7 or j%2==1:
                box(40,dy-14,540,20,PALE if j==7 else GRAY)
            label(pos[0],dy,["全局","均匀","限域"][j//3],9.8,TEAL if j==7 else BODY,j==7,"center")
            label(pos[1],dy,["0","½","1"][j%3],10,INK,False,"center")
            for x,s,v,best in zip(pos[2:],[f"{r[0]}/8",f"{r[1]:.1%}",f"{r[2]:,.0f}",
                    f"{r[3]:+.3f}",f"{r[4]:+.3f}",f"{r[5]:.2f}"],r,winners):
                label(x,dy,s,9.7,INK,v==best,"center")
        line(40,y+230,580,y+230)
    note(676,["每列按未舍入数值加粗尺寸内最优项，读数越低越好，其余列越高越好。α = 0 为同核 MMD，",
              "α = 1 为逐侧归一化 QDM。均匀与限域用同一局部核。均匀在所有站点抽对，限域只改移位。",
              "两列余弦比较期望方向与 C、−D 的梯度。信噪比为 −D 投影均值除以条件标准差，再乘",
              "√(100000 / 期望读数)，仅作独立重复的成本折算。除达标个数外，均按教师取中位数。",
              "读数预算未对齐。降低 D 有时来自学生自相似度下降，单看这列会漏掉教师吸引方向变差。"],20,10.1)
    c.showPage()


def circuit():
    box(40,145,540,178,GRAY)
    label(55,169,"每次重放制备 n 对 Bell 比特，图中每条线代表一个 n 比特寄存器",10,INK,True)
    for y,lab in ((210,"系统"),(266,"参考")):
        label(55,y+4,lab,10,MUTE)
        label(92,y+4,"|0>",10,INK)
        line(115,y,518,y,INK,1.2)
    for x in (180,414):
        line(x,210,x,266,INK,1.2)
        c.setFillColor(HexColor(INK))
        c.circle(x,H-266,3.5,fill=1,stroke=0)
        c.setStrokeColor(HexColor(INK))
        c.circle(x,H-210,8,fill=0,stroke=1)
        line(x,202,x,218,INK,1.1)
    for x,y,w,title in ((141,266,28,"H"),(226,210,52,"Y"),(327,210,118,"查询逆  X†"),(455,266,28,"H")):
        box(x-w/2,y-14,w,28,TEAL)
        label(x,y+4,title,10.7,"#ffffff",True,"center")
    box(493,192,67,92,INK)
    label(526,231,"Z 读出",10,"#ffffff",True,"center")
    label(526,249,"留一位",9.5,"#ffffff",False,"center")
    label(55,305,"Y 来自教师或冻结学生。先筛选，再在同一事件的新副本上将查询门角移位 ±π/2。",9.9,MUTE)
    head(363,"每侧获得一次输出的过程")
    steps=[("1","筛选候选","抽新事件与 N ~ Poisson(2)，N > 120 时丢弃。其余执行 N 次读出，",
                  "全部成功才接受。N = 0 自动通过。全局要求全零，局部每次重抽一对。"),
           ("2","拒绝后补抽","连续失败 j 次后，以 (j − 1 + α) / j 的概率继续尝试，否则输出 0。",
                  "α = 0 只提议一次，α = 1 一直补抽到成功。只用付费结果作决定。"),
           ("3","移位读数","通过后正负各读 4 次，两成功率相减。限域法在受影响的站点中均匀",
                  "抽一对，再乘站点数占比。第一层取门上站点，第二层再含左右邻居。"),
           ("4","合成净方向","每查询每侧 4 个输出取均值。教师减学生，乘共享特征后对 8 个查询",
                  "平均，局部净场另乘 n。保持参数不变，合并全部门方向作全局投影。")]
    for i,(num,title,a,b) in enumerate(steps):
        y=398+72*i
        box(40,y-15,23,23,TEAL)
        label(51.5,y+1,num,10,"#ffffff",True,"center")
        label(77,y+1,title,10.7,INK,True)
        label(164,y,a,10.3)
        label(164,y+19,b,10.3)
        line(40,y+40,580,y+40)
    head(694,"从测量到预期成本")
    note(719,["记单次通过率为 h，带通过指示的移位差均值为 g。完整采样的平均提议次数是 h 的 −α 次幂，",
              "期望输出是 g / h^α。若单次筛选平均用 c 个读数，输出成本为 (c + 8h) / h^α。测量预算",
              "截断可能改变条件均值。此实验不更新生成器，无新增部署或训练调用。"],20,10.3)


def readout():
    page(3,"测量线路  /  冻结诊断","同一条 Bell 线路，三种取位方式",
         "全局位和局部位携带不同信息。均匀和限域移位的目标相同，差异来自估计噪声。")
    circuit()
    c.showPage()


def checks():
    page(4,"可复核性  /  边界与计费","方向反转、配对差与资源账",
         "仅使用新开发教师。各层方向的有限读数和全局评分使用独立随机流，评分不反馈估计器。")
    head(150,"单比特方向反转    /    每侧 32,768 次输出")
    pos=(76,155,244,334,422,520)
    header(177,pos,["α","理论净方向","共同乘数","模拟均值","标准误","两侧读数 / 次"])
    for j,v in enumerate(src[0]["controls"][:3]):
        assert v["case"]=="flip"
        for x,s in zip(pos,[["0","½","1"][j],*[f"{v[k]:+.5f}" for k in ("net","common","measured")],
                            f"{v['se']:.5f}",f"{(v['P']['bill']['reads']+v['Q']['bill']['reads'])/32768:.2f}"]):
            label(x,204+j*22,s,10.2,TEAL if j==1 else BODY,j==1,"center")
    note(274,["共同乘数不能复现中点的反向。同分布零场与等通过率自检通过，两端与原实现逐值相同。",
              "4 比特关联对照保持单站点边缘不变。限域中点对正、负关联分别读出 +0.03261、−0.03262。"])
    head(335,"限域中点相对各方法的双项达标率差    /    百分点")
    pos=(132,316,490)
    header(363,pos,["减去的对照","4 比特均差 [95% 区间]","6 比特均差 [95% 区间]"])
    for i,(j,t) in enumerate(((1,"全局中点"), (4,"均匀中点"), (6,"限域 α = 0"),(8,"限域 α = 1"))):
        label(pos[0],389+22*i,t,10,INK,False,"center")
        for n,x in zip((4,6),pos[1:]):
            m,lo,hi = paired(n,j)
            label(x,389+22*i,f"{m:+.1f}   [{lo:+.1f}, {hi:+.1f}]",10.1,TEAL if m>0 else RUST,True,"center")
    note(481,["同教师先求差再取均值。8 位教师整组重抽 10,000 次，百分位区间为事后描述，未校正多重比较。",
              "每位教师和学生各 8 个冻结参考事件。另取各 16 个独立事件，用 1 − √(1 − F) 算同组去对角",
              "相似度 A、B 及交叉相似度 C。D = A + B − 2C，R = D / (A + B)。学生自项两端均求导。"],18,10.1)
    head(561,"实际模拟读数    /    包括筛选失败、补抽和移位")
    pos=(92,210,344,493)
    header(591,pos,["单元","教师正向","学生参考正向","总读数 = 查询逆"])
    for i,(k,title) in enumerate(((0,"对照"),(4,"4 比特"),(6,"6 比特"),(-1,"合计"))):
        groups = list(src.values()) if k < 0 else [src[k]]
        reads=[sum(t["resources"][s]["reads"] for t in groups) for s in ("teacher","student")]
        for x,s in zip(pos,[title,*[f"{z:,}" for z in [*reads,sum(reads)]]]):
            label(x,617+i*22,s,10.4,INK,i==3,"center")
    note(712,["每事件峰值 21 次，上限 128 次。未触发额外重试上限。精确矩阵诊断和独立评分不占训练预算。",
              "原实现核验重用同一随机路径。所有投影均在共享 A4 初始点，有限经验源不代表连续总体。",
              "完整协议、逐教师投影和门数见 NativeDrifting 下的 NATIVE-030 卡与签名收据。"],19,10.1)
    c.showPage()


if __name__ == "__main__":
    src = data()
    with Progress("report", 5) as pr:
        for name, pages in (("results",[overview,comparisons,readout,checks]),("circuit",[readout])):
            file=OUT/(name+".pdf")
            c=Canvas(str(file),pagesize=(W,H),invariant=1)
            c.setTitle("NATIVE-030  广义 QDM 冻结诊断" if name=="results" else "NATIVE-030  Bell 读出")
            for draw in pages:
                draw()
                pr.advance()
            c.save()
            check=PdfReader(file)
            assert len(check.pages)==len(pages)
            texts=[p.extract_text() for p in check.pages]
            if name=="results":
                assert "92,963,366" in texts[3] and "6 / 8" in texts[0] and "7 / 8" in texts[0]
                assert "19,326" in texts[1] and "0.09879" in texts[3]
            else:
                assert "查询逆" in texts[0]
            subprocess.run(["pdftoppm","-r","144","-f","1","-l","1","-singlefile","-png",
                            str(file),str(OUT/("overview" if name=="results" else name))], check=True)
