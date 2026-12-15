"""NATIVE-034. Build the public figures from the verified development run only."""
import csv
from pathlib import Path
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
from run import read, digest, canonical
from curve_progress import Progress

RUN = ROOT/"runs/NATIVE-034/9c0afa33dfc6907c"
arms = ["local1", "site1"]
outputs = ["half", "last", "average"]
names = ["训练到一半", "最后一次更新", "后半程参数平均"]
W, H = 860, 622
ink, body, gray, grid = "#142F46", "#294559", "#516C7E", "#D5E1E6"
teal, rust, blue = "#006C62", "#A74324", "#325D99"
light, aqua, warm, white = "#F0F5F8", "#E4F3EF", "#FBEEE6", "#FFFFFF"
for face, name in [("reg","msyh.ttc"), ("bold","msyhbd.ttc")]:
    pdfmetrics.registerFont(TTFont(face, "C:/Windows/Fonts/"+name))


def rows(name):
    with (RUN/name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))



def collect():
    man = read(RUN/"manifest.json")
    report = read(RUN/"summary.json")
    sig = digest(canonical(man))
    assert sig == report["signature"] and sig.startswith(RUN.name)
    while man:
        for fn, sha in man["files"].items():
            assert digest((ROOT/fn).read_bytes()) == sha, fn
        man = man.get("parent")
    spec = read(ROOT/"research/protocols/NATIVE-034.json")
    assert spec["arms"] == arms and spec["outputs"] == outputs
    assert report["split"] == "development" and report["decision"] == "unsupported"
    assert report["later_improvement"] and report["larger_source"] == "events"
    assert report["min_L"] > spec["floor"] and min(report["site_p"].values()) >= spec["site_guard"]/3
    bills, data = rows("resources.csv"), rows("pairs.csv")
    assert len(data) == report["panels"] == 96 and len(bills) == report["resources"]["trajectories"] == 512
    assert sum(int(r["inverse"]) for r in bills) == report["resources"]["inverse"] == 512*spec["cap"]
    assert all(int(r["half_paid"]) <= spec["cap"]//2 < int(r["first_in_average"]) for r in bills)
    pairs = {}
    for arm in arms:
        for stage in outputs:
            subset = [r for r in data if r["arm"] == arm and r["output"] == stage]
            assert [int(r["teacher_id"]) for r in subset] == list(range(16))
            for i,r in enumerate(subset):
                l,n,h,w,u,z = [float(r[k]) for k in ("L","N","H","W","U","Z")]
                assert l > 0
                v = dict(L=l,J=n/l,E=1+(h-2*n)/l,V=(h-u)/l,B=1+(u-2*n)/l,
                         A=(h-z)/l,S=(z-w)/l,I=(w-u)/l,R=float(r["R"]),D=float(r["D"]))
                assert abs(v["B"]+v["V"]-v["E"]) < 1e-10
                pairs[arm,stage,i] = v
            for key in ("E","V","B","I","S","A","J","R","D"):
                records = [pairs[arm,stage,i] for i in range(16)]
                weights = [1 if key in ("R","D") else r["L"] for r in records]
                calc = sum(r[key]*w for r,w in zip(records,weights))/sum(weights)
                assert abs(report["arms"][arm][stage][key]["value"]-calc) < 1e-10
    for key, m in report["arms"]["local1"]["average_minus_last"].items():
        a = report["arms"]["local1"]
        assert abs(a["average"][key]["value"]-a["last"][key]["value"]-m["value"]) < 1e-10
    return report, pairs


def stat(k, stage="last", arm="local1"):
    return report["arms"][arm][stage][k]


def val(k, stage="last", arm="local1"):
    return stat(k, stage, arm)["value"]


def ci(k, stage):
    return "[{low:.4f}, {high:.4f}]".format(**stat(k,stage))


def delta(k):
    return val(k,"average_minus_last")


def differences(k, x, y):
    return [pairs["local1",x,i][k]-pairs["local1",y,i][k] for i in range(16)]


def label(x, y, s, size=12, col=body, b=False, align=0, limit=None):
    face = "bold" if b else "reg"
    width = pdfmetrics.stringWidth(s, face, size)
    x -= align*width
    assert 16 < x and x+width < W-16 and 10 < y < H-6, (x, y, width, s)
    assert not limit or width <= limit, (s, width, limit)
    c.setFont(face, size)
    c.setFillColor(HexColor(col))
    c.drawString(x, H-y, s)


def box(x,y,w,h,col):
    c.setFillColor(HexColor(col))
    c.rect(x,H-y-h,w,h,fill=1,stroke=0)


def line(x,y,x2,y2,col=grid,lw=.8):
    c.setStrokeColor(HexColor(col))
    c.setLineWidth(lw)
    c.line(x,H-y,x2,H-y2)


def dot(x,y,r,col):
    c.setFillColor(HexColor(col))
    c.circle(x,H-y,r,stroke=0,fill=1)


def header(num, section, title, sub):
    box(0,0,W,5,teal)
    label(38,33,"NATIVE-034     /     "+section,11,teal,True)
    label(822,33,"10 比特     ·     16 对目标     ·     开发集模拟",11,gray,False,1)
    label(37,78,title,25,ink,True,limit=788)
    label(39,106,sub,13,body,limit=785)
    line(38,582,822,582)
    label(38,604,"NativeDrifting     /     2026-12-14                                      有限副本模拟     ·     512 条训练和 96 组评分已核验",10,gray)
    label(822,604,f"{num:02d}    /    04",11,gray,True,1)


def overview():
    header(1,"等预算对照  /  跨点 α = 1","这轮训练，直接用最后一次参数更准",
           "同一条训练记录，比较三种取法。把后半程的参数平均起来，训练波动变小了，模型学到的目标差异也变小了。")
    label(38,151,"参数取法",13,ink,True)
    label(210,151,"沿正确方向学到的差异幅度",13,ink,True)
    label(749,151,"配对总误差",13,ink,True,.5)
    line(38,165,822,165)
    for i,(stage,col) in enumerate(zip(outputs,[gray,teal,rust])):
        y = 195+46*i
        if i == 1:
            box(38,y-21,784,42,aqua)
        label(48,y+5,names[i],14,col,True)
        w = 2750*val("J",stage)
        box(210,y-10,w,21,col)
        label(220+w,y+6,f"{val('J',stage):.2%}",15,col,True)
        label(749,y+6,f"{val('E',stage):.4f}",16,col,i==1,.5)
    label(38,327,"幅度以真实差异为 100%，不代表准确率。误差越低越好。完全忽略两个目标的差别时，误差为 1。",11.8,gray)
    line(38,345,822,345)
    label(38,380,"为什么平均后反而更差？",16,ink,True)
    label(822,379,"后半程平均与末次相比，右侧为变化量和相对变化",11.4,gray,False,1)
    origin = 350
    for j,(k,name,col) in enumerate([("V","波动减少",teal),("B","偏差平方增加",rust),("E","总误差增加",rust)]):
        y = 414+39*j
        change = delta(k)
        width = change*4670
        label(48,y+5,name,13,ink,j==2)
        box(origin+min(0,width),y-9,abs(width),18,col)
        label(717,y+5,f"{change:+.4f}",14,col,True,1)
        label(812,y+5,f"{change/val(k):+.1%}",13,col,True,1)
    line(origin,394,origin,511,ink,1)
    n = sum(x > 0 for x in differences("E","average","last"))
    box(38,527,784,41,light)
    label(430,553,f"16 对目标里，有 {n} 对用末次参数更准。后半程仍在学习，平均参数损失了部分进步。",13,ink,True,.5)


def detail():
    ratio = val("A")/val("V")
    header(2,"波动来源  /  跨点 α = 1",f"固定起点、门顺序和查询输入后，仍有 {ratio:.1%} 的方差",
           "每个起点换两套门顺序与查询输入，每套再独立抽两次事件与读数。下面的占比只针对末次训练方差。")
    x = 38
    for k,col in [("A",teal),("I",blue),("S",rust)]:
        w = 784*val(k)/val("V")
        box(x,132,w,20,col)
        x += w
    for j,(k,col,t) in enumerate([("A",teal,"固定起点、门序和查询后"),("I",blue,"起点不同"),("S",rust,"门序和查询不同")]):
        x = [38,410,625][j]
        dot(x+5,182,4.5,col)
        label(x+18,186,t,12.3,body)
        label(x+18,213,f"{val(k)/val('V'):.1%}",17,col,True)
    label(38,244,"剩余波动包含事件抽样、筛选、测量，以及早期读数不同导致后续训练走上不同路径的影响。",12.4,ink,True)
    label(38,265,f"这部分占总误差的 {val('A')/val('E'):.1%}，还无法单独算出量子测量噪声的贡献。",12,gray)
    line(38,283,822,283)
    label(38,316,"继续训练和平均参数，哪一种更有用？",15,ink,True)
    label(822,315,"每一列代表一对目标，向下表示误差降低",11.5,gray,False,1)
    for j,(col,text) in enumerate([(teal,"末次减半程"),(rust,"平均减末次")]):
        x = [42,182][j]
        box(x,335,12,12,col)
        label(x+20,346,text,11.7,body)
    def y(v):
        return 421-500*v
    for v in (-.2,-.1,0,.1):
        line(92,y(v),820,y(v),ink if v == 0 else grid,1 if v == 0 else .6)
        label(78,y(v)+4,f"{v:+.1f}" if v else "0",10.3,gray,False,1)
    for i,(advance,avg) in enumerate(zip(differences("E","last","half"),differences("E","average","last"))):
        x = 114+i*45.5
        for offset,v,col in [(-7,advance,teal),(7,avg,rust)]:
            box(x+offset-5.5,min(y(0),y(v)),11,abs(y(v)-y(0)),col)
        label(x,541,f"{i+1:02}",10.3,gray,False,.5)
    label(38,568,"逐对统计为事后描述。从半程到末次，16 对误差都下降。参数平均后，只有第 10 对的误差略低于末次。",11.8,ink,True)


def table():
    header(3,"统计核验","后半程参数平均未通过预先设定的检验",
           "两种读出均用 α = 1。跨点允许在同一事件中换位置读取，定点对照在同一输出槽内只读一个位置。")
    box(38,127,784,27,ink)
    for x,t in [(91,"读出"),(208,"参数取法"),(337,"总误差 E"),(444,"方差 V"),(549,"偏差平方 B"),(654,"投影 J"),(761,"自身误差 R")]:
        label(x,145,t,11.6,white,True,.5)
    for j,arm in enumerate(arms):
        for i,o in enumerate(outputs):
            y = 171+(i+3*j)*23
            if i == 1:
                box(38,y-16,784,23,aqua if j == 0 else light)
            label(91,y,"跨点" if j==0 else "定点",11.5,ink,False,.5)
            label(208,y,names[i],11.5,ink,False,.5)
            for x,k in zip((337,444,549,654,761),("E","V","B","J","R")):
                goal = lambda s: abs(val(k,s,arm)-1) if k=="J" else val(k,s,arm)
                best = goal(o)==min(map(goal,outputs))
                label(x,y,f"{val(k,o,arm):.4f}",12,teal if best else body,best,.5)
        line(38,y+7,822,y+7)
    label(38,313,"粗体为同一读出三种取值中最优的点估计。J 越接近 1 越好，其余越低越好。训练前两个模型参数相同，J 为 0，E 为 1。",10.9,gray)
    label(38,344,"跨点主检验",14.5,ink,True)
    label(822,343,"差值均取平均减末次，方括号为按目标对重抽 10,000 次的 95% 区间",11,gray,False,1)
    tests = [("V","方差变化","上界 < 0","high",0,-1),("E","总误差变化","上界 < 0","high",0,-1),
             ("J","平均参数的投影","下界 > 0","low",0,1),("J","投影变化","下界 > −0.01","low",-.01,1),
             ("R","自身误差变化","上界 < +0.01","high",.01,-1)]
    for j,(k,t,rule,side,bound,direction) in enumerate(tests):
        o = "average" if j==2 else "average_minus_last"
        passed = direction*(stat(k,o)[side]-bound)>0
        y = 370+23*j
        if j%2 == 0:
            box(38,y-16,784,23,light)
        label(50,y,t,11.5)
        label(287,y,f"{val(k,o):+.4f}",11.8,ink,True,1)
        label(325,y,ci(k,o),11.5)
        label(551,y,rule,11.5)
        label(792,y,"通过" if passed else "未通过",11.5,teal if passed else rust,True,1)
    label(38,489,"五项须全部通过。16 对全部纳入。定点交换检验的三个 p 值均超过 0.01/3，平均目标分离度最低为 0.0641，超过 0.00001。",10.8,gray)
    label(38,518,f"末次减半程的投影变化 {val('J','last_minus_half'):+.4f} {ci('J','last_minus_half')}，偏差平方变化 {val('B','last_minus_half'):+.4f} {ci('B','last_minus_half')}。",11.7,ink,True)
    label(38,540,f"末次固定调度后方差减门序与查询方差为 {val('A_minus_S'):+.4f} {ci('A_minus_S','last')}。以上为辅助诊断。",11.3)
    label(38,562,"评分用两组独立的 64 个输入交叉计算全局核 1 − √(1 − F)，另用 1,024 个输入检查两端响应。评分不反馈给训练。",11.3)


def circuit():
    header(4,"训练线路与预算","同一事件可以重放，每次只读一对比特",
           "每条线代表 10 个比特。H 和受控 X 逐对执行。M 代表计算基测量，选中位置的两个结果都为 0 才算通过。")
    box(38,127,784,142,light)
    for x,t in [(220,"制备 Bell 对"), (434,"相对过程"), (610,"解码"), (745,"读出")]:
        label(x,148,t,11.5,gray,True,.5)
    for y,t in [(181,"系统  |0〉"),(240,"参考  |0〉")]:
        label(57,y+4,t,11.5,ink)
        line(132,y,770,y,ink,1.4)
        box(725,y-13,40,26,ink)
        label(745,y+4,"M",12,white,True,.5)
    for x in (266,572):
        line(x,181,x,240,ink,1.5)
        dot(x,181,4,ink)
        c.setStrokeColor(HexColor(ink))
        c.circle(x,H-240,10,stroke=1,fill=0)
        line(x,230,x,250,ink,1.5)
    for x,t,w,col in [(185,"H",38,ink),(355,"源  Y",88,teal),(483,"查询  U†",94,teal),(653,"H",38,ink)]:
        box(x-w/2,167,w,28,col)
        label(x,185,t,12,white,True,.5)
    for y,t,msg in [(294,"跨点","筛选时每份副本在全链随机抽一对。移位时在当前门能影响的集合 S 内随机抽一对。"),
                    (318,"定点","每个输出槽先在 S 内随机抽一对。该槽的筛选、重试和移位都只读这一对。")]:
        label(40,y,t,12.3,teal,True)
        label(108,y,msg,11.8)
    line(38,333,822,333)
    msgs = [
        "两层 Ising 开链。每个门取 8 个查询，在教师和冻结学生两侧各抽 4 槽。源给匿名事件，学习器看不到目标参数。",
        "每个事件的筛选次数服从均值为 2 的泊松分布。超过 120 次就拒绝。α = 1 筛选失败后换事件重试。",
        "全通过后对同一事件做正负移位各 4 次，每个事件最多用 128 份副本。移位成功率之差乘 |S|，再对 4 槽取平均。",
        "教师和学生作差，按特征加权并对 8 个查询取平均。每次更新一个门的四个系数，Adam 学习率 0.03。"]
    for i,s in enumerate(msgs):
        label(38,355+22*i,s,11.6)
    r = report["resources"]
    box(38,439,784,85,light)
    label(50,460,f"每条 4,194,304 次模拟读数，三种取法共用预算。逆查询与 Bell 读出各 {r['inverse']:,} 次，含尾批 {r['tail']:,} 次。",11.5,ink,True)
    label(50,483,f"教师正向 {r['teacher']:,} 次，学生正向 {r['student']:,} 次。拒绝 {r['P_rejected']+r['Q_rejected']:,}，补抽 {r['P_retry']+r['Q_retry']:,}，单事件最多 {max(r['P_peak'],r['Q_peak'])} 次。",11.3)
    label(50,505,f"逻辑 CX 数量为教师 {r['teacher_cx']:,}，学生与查询逆 {r['student_cx']:,}，Bell 制备和解码 {r['bell_cx']:,}。超限丢弃为 0。",11.2)
    label(38,548,"后半程每次完整更新后的参数等权平均，不反馈训练。生成时抽三维潜变量，按所选权重执行一次学生线路。",12,teal,True)
    label(38,569,f"数据来自 NATIVE-032 的开发教师，未用新教师确认。   development   /   runs/NATIVE-034/{RUN.name}/summary.json",10.3,gray)


def build():
    global c, report, pairs
    with Progress("Build and verify PDF",11) as bar:
        report, pairs = collect()
        assert [i+1 for i,x in enumerate(differences("E","average","last")) if x<=0] == [10]
        assert max(differences("E","last","half")) < 0 and max(differences("J","average","last")) < 0
        assert min(differences("B","average","last")) > 0 and min(differences("J","last","half")) > 0
        bar.advance()
        for name, pages in [("results",[overview,detail,table,circuit]),("circuit",[circuit])]:
            c = Canvas(str(OUT/(name+".pdf")),pagesize=(W,H),invariant=True)
            c.setTitle("十比特局部 QDM 的后半程参数平均" if name=="results" else "十比特局部 QDM 的读出线路")
            c.setAuthor("NativeDrifting")
            for page in pages:
                page()
                c.showPage()
                bar.advance()
            c.save()
        texts = [p.extract_text() for p in PdfReader(OUT/"results.pdf").pages]
        assert len(texts) == 4 and texts[-1] == PdfReader(OUT/"circuit.pdf").pages[0].extract_text()
        for o in outputs:
            assert f"{val('J',o):.2%}" in texts[0] and f"{val('E',o):.4f}" in texts[0]
            for arm in arms:
                for k in ("E","J","V","B","R"):
                    assert f"{val(k,o,arm):.4f}" in texts[2]
        for k in ("V","B","E"):
            assert f"{delta(k):+.4f}" in texts[0]
        assert f"{val('A')/val('V'):.1%}" in texts[1]
        assert f"{report['resources']['inverse']:,}" in texts[-1]
        bar.advance()
        for i,name in enumerate(("overview","pairs","comparison","circuit"),1):
            subprocess.run(["pdftoppm","-png","-scale-to","1720","-f",str(i),"-l",str(i),
                            "-singlefile","results.pdf",name],cwd=OUT,check=True)
            bar.advance()


if __name__ == "__main__":
    build()
