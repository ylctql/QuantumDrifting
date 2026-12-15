"""Build only from the verified 032 matched-pair bundle. See the experiment note for commands."""
from pathlib import Path
import math
import subprocess
import sys
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas
from pypdf import PdfReader

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / "research"))
from run import read, digest, canonical
from curve_progress import Progress

RUN = ROOT / "runs/NATIVE-032/031e5300f631490e"
W, H = 820, 610
ink, body, muted, rule = "#102D43", "#243F51", "#526B7B", "#CEDDE0"
green, orange, blue, wash = "#00776C", "#BB5424", "#455DAD", "#EBF5F3"
color = {"local":green,"site":orange,"global":blue}
labels = {"local":"跨点","site":"定点","global":"全局"}
for name, face in (("reg","msyh.ttc"),("bold","msyhbd.ttc")):
    pdfmetrics.registerFont(TTFont(name, "C:/Windows/Fonts/"+face))


def collect():
    spec = read(ROOT/"research/protocols/NATIVE-032.json")
    report = read(RUN/"summary.json")
    man = read(RUN/"manifest.json")
    sig = digest(canonical(man))
    assert sig == report["signature"] and sig.startswith(RUN.name)
    for f,h in man["files"].items():
        assert digest((ROOT/f).read_bytes()) == h, f
    count = tail = shots = 0
    groups = {}
    for f in RUN.glob("n*-a*.json"):
        obj = read(f)
        b = obj["body"]
        assert digest(canonical(b)) == obj["sha256"] and sig == b["signature"]
        n,i,s,m,a = b["key"]
        assert f.name == f"n{n}-t{i:03}-r{s}-{m}-a{2*a}.json"
        state = b["state"]
        count += 1
        shots += state["executed"]["inverse"]
        tail += state["points"]["total"][-1]["tail"]
        for p in state["points"]["total"]:
            g = groups.setdefault((n,m,a,p["cap"]), [])
            g.append((sum(x["C"]-x["wrong"] for x in p["panels"])/2, state["gap"]))
    assert count == report["paths"] == 384 and shots == report["totals"]["inverse"] == count*2**22
    grid = {(v["n"],v["mode"],v["alpha"],v["budget"]):v for v in report["curves"]}
    for k,g in groups.items():
        assert len(g)==32 and abs(grid[k]["J"]-2*sum(x for x,y in g)/sum(y for x,y in g))<1e-10
    p = report["primary"]
    for i,n in enumerate(spec["widths"]):
        u,v = (grid[n,m,1,2**22]["J"] for m in ("local","site"))
        assert p["by_width"][i]==[u,u-v]
    extra = read(OUT/"residual.json")
    assert extra["parent"] == sig and extra["script"] == digest((OUT/"residual.py").read_bytes())
    for r in extra["summary"]:
        assert abs(r["J"]-grid[r["n"],r["mode"],r["alpha"],2**22]["J"])<1e-12
        assert abs(r["error"]-1-r["H_over_L"]+2*r["J"])<1e-12
    report["residual"] = extra["summary"]
    return report,grid,tail


def txt(x,y,s,size=12,clr=body,b=False,align=0):
    f = "bold" if b else "reg"
    width = pdfmetrics.stringWidth(s,f,size)
    x -= align*width
    assert x>=16 and x+width<W-16 and 10<y<H-7, (s,x,width)
    c.setFont(f,size)
    c.setFillColor(HexColor(clr))
    c.drawString(x,H-y,s)


def mid(x,y,s,size=12,clr=body,b=False):
    txt(x,y,s,size,clr,b,.5)


def line(x,y,x2,y2,clr=rule,lw=.8):
    c.setLineWidth(lw)
    c.setStrokeColor(HexColor(clr))
    c.line(x,H-y,x2,H-y2)


def rect(x,y,w,h,clr):
    c.setFillColor(HexColor(clr))
    c.rect(x,H-y-h,w,h,stroke=0,fill=1)


def dot(x,y,r,clr):
    c.setFillColor(HexColor(clr))
    c.circle(x,H-y,r,fill=1,stroke=0)


def page(k,topic,title,lead):
    txt(39,30,"NATIVE DRIFTING    /    032",10,green,True)
    txt(780,30,topic,10,muted,False,1)
    line(39,43,781,43)
    txt(39,82,title,22,ink,True)
    txt(39,110,lead,12.5,body)
    line(39,570,781,570)
    txt(39,591,"两层 Ising 过程生成    /    开发模拟    ·    2026.12.13    ·    "+RUN.name,9.3,muted)
    txt(781,591,f"0{k}    /    06",10,green,True,1)


def endpoint(n,m,a=1):
    return grid[n,m,a,2**22]


def ci(v):
    return f"[{v['low']:+.3f}, {v['high']:+.3f}]"


def overview():
    p = report["primary"]
    result = {"supported":"达到预设的跨区关联恢复条件", "unsupported":"未达到预设的关联恢复幅度",
              "inconclusive":"跨区关联恢复的证据仍不充分"}[report["decision"]]
    page(1,"全局盲评    /    主结果", "局部 QDM 能区分跨区关联，10 比特仍有较大偏差",
         "两位教师在每个单站点上都同分布。跨点读出在 32 对中有 31 对更接近正确配对，差异的整体误差见第 5 页。")
    txt(39,150,"配对投影 J",15,ink,True)
    txt(155,150,"越高越能区分配对。忽略关联时总体为 0，精确复现时为 1。",11.4,muted)
    vals = [endpoint(n,m) for n in (6,10) for m in ("local","site","global")]
    lo = min(-.10,min(v["low"] for v in vals)-.025)
    hi = max(.32,max(v["high"] for v in vals)+.025)
    def xx(z):
        return 197+(z-lo)/(hi-lo)*366
    for z in [0,.25]:
        line(xx(z),180,xx(z),389,muted if not z else "#A1BCB6",1)
        mid(xx(z),174,"0" if not z else "0.25",10,muted)
    for j,v in enumerate(vals):
        y = 196+31*j+(15 if j>=3 else 0)
        col = color[v["mode"]]
        if j%3==0:
            txt(39,y+4,str(v["n"])+" 比特",12,ink,True)
        txt(121,y+4,labels[v["mode"]],12,col,True)
        line(xx(v["low"]),y,xx(v["high"]),y,col,2)
        dot(xx(v["J"]),y,4.6,col)
        txt(589,y+4,f"{v['J']:+.3f}",12,col,True)
        txt(658,y+4,ci(v),10.6,muted)
    line(39,274,781,274)
    txt(39,410,"图中均为 α = 1，横线表示各尺寸的 95% 教师对重抽区间。全局位是信息权限不同的辅助对照。",10.7,muted)
    rect(39,429,742,78,wash)
    for j,label in enumerate(["两尺寸等权 J","跨点 J 减定点 J"]):
        x = 55+j*365
        txt(x,453,label,11,green,True)
        txt(x,487,f"{p['estimates'][j]:+.3f}",20,ink,True)
        txt(x+112,484,f"97.5% 区间   [{p['low'][j]:+.3f}, {p['high'][j]:+.3f}]",11.6,body)
    txt(39,531,result+"。等权 J 点估计达到 0.25，两个主区间下界均为正，两尺寸均同向且 C 升、D 降。",11)
    txt(39,553,"每个尺寸 16 对新教师。每位教师、每种方法使用 4,194,304 次模拟读数。J 只衡量指定方向的投影。",11)


def design():
    page(2,"实验设计    /    相同边缘", "只把右区的一路输入反号",
         "两层重复同一组 RX、RZ 与相邻 ZZ 旋转。偏置和其余两路输入在一对教师间保持一致，中央的耦合门仍在。")
    for x,col,label in [(268,green,"左区"),(458,muted,"间隔区"),(648,blue,"右区")]:
        mid(x,159,label,12.3,col,True)
    for j in range(2):
        y = 195+53*j
        txt(45,y+5,["教师  +","教师  −"][j],13,ink,True)
        line(175,y,741,y,muted,1.5)
        for i in range(10):
            x = 175+i*63
            col = green if i<4 else ("#DCE6E9" if i<6 else blue)
            dot(x,y,16,col)
            s = "0" if i in (4,5) else ("−x" if i>=6 and j else "x")
            mid(x,y+4,s,11.2,ink if i in (4,5) else "#FFFFFF",True)
    txt(39,293,"图示 10 比特。x 代表第一路余弦输入。仅区内门带该路系数，6 比特时左右各有两个站点，间隔区仍为两个。",10.9,muted)
    line(39,314,781,314)
    txt(39,349,"一个事件只看一个站点",15,orange,True)
    txt(420,349,"同一事件可以换站点",15,green,True)
    left = ["一次局部读出只依赖该站点的演化算子。两层内，",
            "任何站点都无法同时看到两区的第一路系数。",
            "左半站点的两位教师逐事件相同。右半只需把",
            "隐藏输入反号，所有查询的局部通过概率就相同。",
            "输入分布关于零对称，固定站点反复读也无法辨别。"]
    right = ["在给定其余输入和 |x| 后，记 x 的符号为 σ。",
             "平均单对成功率可写成 a + σ(u ± v)，其中 u、v",
             "分别是左、右对反号敏感的部分。两次筛选使用",
             "同一事件时，正负教师的平均双成功率相差 4uv。",
             "跨点重放因此可能把关联带入漂移。"]
    for i,(l,r) in enumerate(zip(left,right)):
        txt(39,383+24*i,l,11.9)
        txt(420,383+24*i,r,11.9)
    rect(39,512,742,42,wash)
    mid(410,538,"这一步只说明信息可能出现。对其他输入平均后仍可能相消，学习效果要由独立评分判断。",12,green,True)


def table():
    page(3,"全部方法    /    正确配对与远端响应", "全局分布误差和配对投影回答不同问题",
         "C 越大越接近对应教师，D 和 R 越小越好。J 衡量学生能否区分两位教师，命中指正确配对优于交换配对。")
    xx = [76,135,181,246,329,414,497,574,657,741]
    rect(39,132,742,28,ink)
    for x,s in zip(xx,["比特","读出","α","J","命中","C","D","R","端点投影","同号"]):
        mid(x,151,s,10.8,"#FFFFFF",True)
    for i,n in enumerate((6,10)):
        raw = [endpoint(n,m,a) for m in ("local","site","global") for a in (0,1)]
        for j,r in enumerate(raw):
            y = 178+22*j+149*i
            if j%2==1:
                rect(39,y-15,742,21,"#F0F5F6")
            mid(xx[0],y,str(n) if not j else "",11,ink,True)
            mid(xx[1],y,labels[r["mode"]],11,color[r["mode"]],True)
            mid(xx[2],y,str(r["alpha"]),11)
            for k,field in enumerate(["J","correct","C","D","R","probe_alignment","probe_agree"]):
                value = r[field]
                select = max if field=="C" else min
                best = field in ("C","D","R") and value==select(t[field] for t in raw)
                label = f"{value}/16" if field in ("correct","probe_agree") else f"{value:.4f}"
                mid(xx[k+3],y,label,10.9,ink if best else body,best)
        line(39,y+12,781,y+12)
    start = [grid[n,"local",1,0] for n in (6,10)]
    txt(39,474,"初始 R     "+ "        ".join(f"{v['n']} 比特   {v['R']:.4f}" for v in start)+
        "             C、D、R 按每个尺寸六臂的未舍入数值标粗最优项。",11.3,ink,True)
    txt(39,501,"端点投影用首末两个站点的 RX 正负移位响应乘积，比较学生和教师的成对差。1 表示沿该观测方向等幅恢复。",11.3)
    txt(39,524,"同号按教师对计算端点差方向一致的组数。端点投影和 J 都可以超过 1，过大也可能代表模型放大关联。",11.3)
    txt(39,548,"α = 0 和全局位只作辅助观察。每位教师训练一次，主比较按整对教师重抽，不把面板或预算点计为新教师。",10.7,muted)


def curves():
    page(4,"预算变化    /    有限副本与资源账","随着训练推进，配对投影怎样变化？",
         "图示 α = 1 的全部登记档位。每个点取相同 16 对教师，曲线连接同一条训练路径的累计预算截点。")
    modes = ["local","site","global"]
    for j,m in enumerate(modes):
        x = 318+90*j
        line(x,141,x+18,141,color[m],2.5)
        txt(x+25,145,labels[m],11,color[m],True)
    budgets = [0,2**18,2**20,2**21,2**22]
    values = [r["J"] for r in grid.values() if r["alpha"]==1]
    top = max(.3,math.ceil((max(values)+.03)*10)/10)
    bot = min(-.1,math.floor((min(values)-.03)*10)/10)
    def pos(v):
        return 342-151*(v-bot)/(top-bot)
    for idx,n in enumerate((6,10)):
        left = 88+380*idx
        txt(left-47,169,f"{n} 比特   /   J",12,ink,True)
        for y in (bot,0,top):
            txt(left-10,pos(y)+4,f"{y:.1f}",10,muted,False,1)
            line(left,pos(y),left+286,pos(y),muted if not y else rule)
        for j,name in enumerate(["初始","26.2","104.9","209.7","419.4"]):
            mid(left+71.5*j,362,name,10.2,muted)
        for m in reversed(modes):
            pts = [(left+71.5*j,pos(grid[n,m,1,b]["J"])) for j,b in enumerate(budgets)]
            for p,q in zip(pts,pts[1:]):
                line(*p,*q,color[m],1.9)
            for p in pts:
                dot(*p,3.2,color[m])
    mid(410,387,"累计总测量次数，单位为万次。横轴按预设档位等距排列。",10.6,muted)
    line(39,403,781,403)
    t = report["totals"]
    txt(39,430,f"384 条轨迹合计   {t['inverse']:,} 次模拟读数",14.2,ink,True)
    txt(39,457,f"教师正向 {t['teacher']:,} 次，学生正向 {t['student']:,} 次，查询逆 {t['inverse']:,} 次，含末批尾数 {tail:,} 次。",11.3)
    h,r,u,a = [sum(t[s+"_"+k] for s in "PQ") for k in ("handles","rejected","retry","over_cap")]
    txt(39,481,f"源句柄 {h:,} 个，拒绝 {r:,} 次，重试 {u:,} 次，超限丢弃 {a:,} 次。教师重放峰值 {t['P_peak']} 次。",11.3)
    txt(39,505,f"逻辑 CX    教师 {t['teacher_cx']:,} 次，学生正向与查询逆 {t['student_cx']:,} 次，Bell 准备与解码 {t['bell_cx']:,} 次。",11.3)
    txt(39,541,"全局评分使用两份 64 + 64 事件面板。辅助端点评分用 1,024 个潜输入。模拟器真值不反馈训练，无硬件调用。",10.7,muted)


def residual():
    page(5,"事后检查    /    全局差异", "差异大小接近，方向仍会偏离",
         "复用原评分面板，把学生之间的差异与教师之间的差异直接比较。这里没有增加训练样本，也不改变主判据。")
    data = {(r["n"],r["mode"],r["alpha"]):r for r in report["residual"]}
    rect(39,137,742,61,wash)
    mid(410,163,"相对平方误差 E = 1 + H/L − 2J",15,green,True)
    mid(410,185,"H 是两学生的全局核距离平方，L 是两教师的对应量。分子和分母先在组间求和。",11.7,ink)
    txt(39,230,"若两个学生输出完全相同的分布，E = 1。若准确重现教师之间的差异，E = 0。这个指标不衡量共同的边缘误差。",11.4)
    xs = [99,206,310,398,500,657]
    rect(39,250,742,30,ink)
    for x,s in zip(xs,["比特","跨点 α","H/L","J","E 越低越好","E 的 95% 描述区间"]):
        mid(x,270,s,11,"#FFFFFF",True)
    for i,n in enumerate((6,10)):
        best = min(data[n,"local",a]["error"] for a in (0,1))
        for a in (0,1):
            y = 301+64*i+32*a
            r = data[n,"local",a]
            if a:
                rect(39,y-20,742,29,"#F2F6F7")
            for x,s in zip(xs,[str(n),str(a),f"{r['H_over_L']:.3f}",f"{r['J']:.3f}",
                               f"{r['error']:.3f}","[{:.3f}, {:.3f}]".format(*r["interval"])]):
                mid(x,y,s,12,ink,x==500 and best==r["error"])
    line(39,412,781,412)
    r = data[10,"local",1]
    corr = r["J"]/math.sqrt(r["H_over_L"])
    txt(39,448,f"10 比特、α = 1    合并各组差异向量后，方向余弦估计为 {corr:.3f}。",14,ink,True)
    txt(39,475,f"即使事后按同一比例缩放学生差异，使本批 E 最小，最小值仍约为 {1-corr**2:.3f}。仅校正幅度难以解决偏差。",12)
    txt(39,499,"偏差可能包含两次训练各自的随机误差。每位教师只训练一次，当前数据无法分开随机波动和系统性偏差。",12)
    txt(39,537,"下一步先重复同一教师的独立训练，再交叉比较两次得到的差异向量。该复核能估计跨训练可重复的成分。",11.7,green,True)


def circuit():
    page(6,"测量线路    /    训练与推理","只改变如何读取同一事件",
         "每条线代表 n 个比特。每一份副本独立制备。H 和受控 X 逐对并行，右侧 M 表示计算基测量。")
    rect(39,133,742,160,"#F1F6F7")
    for x,label in [(225,"制备 Bell 对"),(422,"相对过程"),(606,"解码"),(714,"读出")]:
        mid(x,155,label,11,muted,True)
    for y,label in [(192,"系统  |0〉"),(259,"参考  |0〉")]:
        txt(60,y+4,label,11.5,ink)
        line(133,y,743,y,ink,1.4)
        rect(695,y-14,38,28,ink)
        mid(714,y+4,"M",12,"#FFFFFF",True)
    for x in (266,567):
        line(x,192,x,259,ink,1.4)
        dot(x,192,4,ink)
        c.setStrokeColor(HexColor(ink))
        c.circle(x,H-259,10,fill=0,stroke=1)
        line(x,249,x,269,ink,1.4)
    for x,label,w,col in [(189,"H",38,ink),(359,"源  Y",88,green),(480,"查询  U†",92,green),(646,"H",38,ink)]:
        rect(x-w/2,177,w,30,col)
        mid(x,196,label,12,"#FFFFFF",True)
    for j,(m,screen,shift) in enumerate([
        ("local","每份筛选副本在全链均匀抽一对","在门影响集合 S 内逐份抽一对，差乘 |S|"),
        ("site","每个槽先在 S 抽一对，整槽固定","保留该对，包含重试与移位，差乘 |S|"),
        ("global","所有站点同时全零才算成功","移位也取全局联合成功位，直接作差")]):
        y = 324+j*35
        txt(44,y,labels[m],12,color[m],True)
        txt(135,y,screen,11.7)
        txt(445,y,shift,11.7)
        line(39,y+12,781,y+12)
    txt(39,434,"每门取 8 个查询，每查询在教师和冻结学生两侧各取 4 槽。筛选次数服从均值 2 的泊松分布，超过 120 则拒绝。",11.4)
    txt(39,458,"筛选全成功时，同一事件正负移位各读 4 次。失败时 α = 0 记零，α = 1 换句柄重试。每句柄上限 128 次。",11.4)
    txt(39,482,"两侧均值作差，经共享特征回传到一个门的四维系数。每轮无放回随机遍历门，Adam 学习率 0.03。",11.4)
    rect(39,510,742,42,wash)
    mid(410,536,"推理只抽三维均匀潜变量，由学生权重产生两层门角，执行一次正向线路。无需教师或筛选。",12,green,True)


def build():
    global c, report, grid, tail
    with Progress("Report and circuit",13) as bar:
        report, grid, tail = collect()
        bar.advance()
        for name, pages in [("results",[overview,design,table,curves,residual,circuit]),("circuit",[circuit])]:
            c = Canvas(str(OUT/(name+".pdf")), pagesize=(W,H),invariant=True)
            c.setTitle("局部 QDM 能否学到跨区关联" if name=="results" else "局部 QDM 读出线路")
            c.setAuthor("NativeDrifting")
            for fn in pages:
                fn()
                c.showPage()
                bar.advance()
            c.save()
        texts = [p.extract_text() for p in PdfReader(OUT/"results.pdf").pages]
        assert len(texts)==6 and texts[-1]==PdfReader(OUT/"circuit.pdf").pages[0].extract_text()
        for r in report["residual"]:
            if r["mode"]=="local":
                assert f"{r['error']:.3f}" in texts[4]
        for v in report["primary"]["estimates"]:
            assert f"{v:+.3f}" in texts[0]
        for n in (6,10):
            for m in ("local","site","global"):
                for a in (0,1):
                    for k in ("R","J","D"):
                        assert f"{endpoint(n,m,a)[k]:.4f}" in texts[2]
        assert f"{report['totals']['inverse']:,}" in texts[3]
        bar.advance()
        for pg,name in ((1,"overview"),(4,"curves"),(5,"residual"),(6,"circuit")):
            subprocess.run(["pdftoppm","-png","-scale-to","1800","-f",str(pg),"-l",str(pg),
                            "-singlefile","results.pdf",name],cwd=OUT,check=True)
            bar.advance()


if __name__ == "__main__":
    build()
