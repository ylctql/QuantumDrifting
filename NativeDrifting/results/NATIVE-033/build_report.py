"""NATIVE-033. Build the public figures from the verified development run only."""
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

RUN = ROOT/"runs/NATIVE-033/85ba3f8e36becb48"
arms = ["local1", "local0", "site1"]
names = ["跨点  α = 1", "跨点  α = 0", "定点  α = 1"]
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
    sig = digest(canonical(man))
    for block in (man, man["parent"]):
        for fn, sha in block["files"].items():
            assert digest((ROOT/fn).read_bytes()) == sha, fn
    report = read(RUN/"summary.json")
    assert sig.startswith(RUN.name) and sig == report["signature"]
    assert report["decision"] == "variance" and report["split"] == "development"
    assert report["site_p"] >= .01 and report["min_L"] > 1e-5
    assert report["arms"]["local1"]["delta"]["low"] > 0
    bills, data = rows("resources.csv"), rows("pairs.csv")
    assert len(data) == 48 and len(bills) == report["resources"]["trajectories"] == 576
    assert report["resources"]["inverse"] == sum(int(x["inverse"]) for x in bills) == 576*2**22
    pairs = {}
    for a in arms:
        q = [x for x in data if x["arm"] == a]
        assert [int(x["teacher_id"]) for x in q] == list(range(16))
        pairs[a] = []
        for r in q:
            l, n, h, w, u, pool = [float(r[k]) for k in ("L","N","H","W","U","pooled")]
            assert l > 0 and abs(pool-u-(w-u)/3-(h-w)/6) < 1e-10
            pairs[a].append(dict(L=l, J=n/l, E=1+(h-2*n)/l, nested=1+(pool-2*n)/l,
                                 B=1+(u-2*n)/l, T=(h-w)/l, I=(w-u)/l))
        for k in ("E","J","nested","I","T","B"):
            weighted = sum(v["L"]*v[k] for v in pairs[a])/sum(v["L"] for v in pairs[a])
            assert abs(report["arms"][a][k]["value"]-weighted) < 1e-10
    assert [sum(v["nested"] < 1 for v in pairs[a]) for a in arms] == [15,16,0]
    return report, pairs


def val(key, a="local1"):
    return report["arms"][a][key]["value"]


def ci(key, a="local1"):
    return "[{low:.4f}, {high:.4f}]".format(**report["arms"][a][key])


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
    label(38,33,"NATIVE-033     /     "+section,11,teal,True)
    label(822,33,"10 比特     ·     16 对目标     ·     开发集模拟",11,gray,False,1)
    label(37,78,title,25,ink,True,limit=788)
    label(39,106,sub,13,body,limit=785)
    line(38,582,822,582)
    label(38,604,"NativeDrifting     /     2026-12-14                                      有限副本模拟     ·     576 条训练记录已核验",10,gray)
    label(822,604,f"{num:02d}    /    04",11,gray,True,1)


def overview():
    fall = 1-val("nested")/val("E")
    header(1,"核心结果",f"混合 6 个模型，配对误差降低了 {fall:.1%}",
           "只看一个位置时，两个目标完全一样。要区分它们，模型得学会两端如何一起变化。")
    label(38,149,"跨点读出  α = 1",15,ink,True)
    label(822,148,"相对平方误差越低越好，0 表示配对差异完全吻合",11.5,gray,False,1)
    start, scale = 219, 315
    ref = start+scale
    for k, title, col, y in [("E","单个模型的平均误差",blue,185),
                              ("nested","6 个模型等权混合",teal,246)]:
        v = val(k)
        label(38,y+22,title,14,ink,True)
        box(start,y,scale*v,32,col)
        label(start+scale*v-10,y+23,f"{v:.4f}",18,white,True,1)
    c.setDash(4,3)
    line(ref,165,ref,287,ink,1.5)
    c.setDash()
    label(ref,305,"1.000  把两个目标当成一样",12,ink,True,.5)
    label(38,337,"混合时，每次随机选一个模型生成结果。6 个模型来自 3 个起点，每个起点训练 2 次，训练量是单次的 6 倍。",12)
    line(38,359,822,359)
    label(38,394,"单个模型的误差从哪里来？",16,ink,True)
    v = val("V")/val("E")
    for x, w, col, lab in [(38,784*v,teal,f"每次训练的波动    {v:.1%}"),
                            (38+784*v,784*(1-v),rust,f"反复训练仍会留下的偏差    {1-v:.1%}")]:
        box(x,412,w,50,col)
        label(x+w/2,444,lab,15,white,True,.5)
    label(38,492,f"起点不同只占总误差的 {val('I')/val('E'):.1%}。",13.5,teal,True)
    label(38,516,f"即使起点一样，训练过程的波动仍占 {val('T')/val('E'):.1%}。",12,body)
    label(459,492,"模型低估了两个目标的差别。",13.5,rust,True)
    label(459,516,f"沿真实差异的方向，平均学到的幅度只有 {val('J'):.1%}。",12)
    box(38,538,784,32,light)
    label(430,559,"混合能减少波动，但无法自动补足差异。这里衡量两目标之间的差别，完整分布是否学对仍待验证。",11.8,ink,True,.5)


def detail():
    header(2,"逐对结果","混合后，16 对目标中有 15 对的误差低于 1",
           "每行是一对目标。圆点越靠左，误差越小。1 是完全忽略两个目标差异时的误差。")
    left, wid = 88, 440
    def x(v):
        return left+(v-.75)/1.15*wid
    dot(50,144,5,teal)
    label(62,148,"混合 6 个模型",12,teal,True)
    dot(207,144,5,blue)
    label(219,148,"单个模型的平均误差",12,blue,True)
    label(524,148,"跨点  α = 1",11,gray,True,1)
    for tick in (.8,1.,1.2,1.4,1.6,1.8):
        strong = tick == 1
        line(x(tick),188,x(tick),556,ink if strong else grid,1.35 if strong else .7)
        label(x(tick),180,f"{tick:.1f}",11,ink if strong else gray,strong,.5)
    for i,v in enumerate(pairs["local1"]):
        y = 201+22.9*i
        label(62,y+4,f"{i+1:02d}",10,gray,False,1)
        a,b = x(v["nested"]), x(v["E"])
        line(a,y,b,y,"#ACBFCC",1.9)
        dot(a,y,4.5,teal)
        dot(b,y,4.5,blue)
    line(548,134,548,557)
    label(571,150,"低于 1 的目标对数",14,ink,True)
    label(571,178,"方法",11,gray)
    label(715,178,"单次均值",11,gray,False,.5)
    label(793,178,"混合后",11,gray,False,.5)
    for i,a in enumerate(arms):
        y = 208+35*i
        line(571,y-20,822,y-20)
        label(571,y,names[i],12,ink)
        for xx,k in [(715,"E"), (793,"nested")]:
            n = sum(v[k] < 1 for v in pairs[a])
            label(xx,y,f"{n} / 16",12,teal if n else gray,True,.5)
    line(571,293,822,293)
    label(571,325,"为什么固定位置不行？",14,ink,True)
    for i,s in enumerate(["两个目标在每个位置上看起来一样。",
                          "反复只看同一位置，无法看出它们",
                          "两端的变化是怎样相互关联的。"]):
        label(571,352+i*21,s,12,body)
    label(571,438,"跨位置读取能看到一部分关联。",13,teal,True)
    for i,s in enumerate(["两种跨点方法都能改善配对。",
                          "本次没有预先设定两种 α 的胜负检验，",
                          "无法据此断言哪个参数更好。"]):
        label(571,464+i*21,s,11.9)
    label(571,546,"逐对计数为事后描述，主检验见下页。",10.8,gray)


def table():
    header(3,"统计核验","训练波动略大于偏差，两者都不可忽视",
           "同一对目标分别从三个起点训练，每个起点换随机数重练一次。两次之间变化的部分，反映固定起点后的波动。")
    box(38,126,784,32,ink)
    label(49,147,"指标",12,white,True)
    xs = (337,530,722)
    for x,name in zip(xs,names):
        label(x,147,name,12,white,True,.5)
    items = [("J","配对投影 J，目标为 1",1),("E","单次相对平方误差 E",-1),
             ("nested","本次 3 × 2 混合误差",-1),("independent6","6 次独立训练混合，推算",-1),
             ("B","偏差平方 B",-1),("I","初值方差 I",0),("T","固定初值后的方差 T",0),
             ("delta","总方差减偏差平方 Δ",0),("D","自身目标距离 D",-1),("R","自身目标相对误差 R",-1)]
    for i,(key,title,direction) in enumerate(items):
        y = 158+24*i
        if i == 7 or i % 2 == 0:
            box(38,y,784,24,aqua if i==7 else light)
        label(49,y+16,title,11.2,ink,i==7)
        best = max(direction*val(key,a) for a in arms)
        for x,a in zip(xs,arms):
            bold = direction != 0 and val(key,a)*direction == best
            label(x-88,y+16,f"{val(key,a):.4f}",10.8,teal if bold else ink,bold)
            label(x-35,y+16,ci(key,a),10.1,gray,limit=135)
    label(38,418,"方括号为按目标对整体重抽 10,000 次的 95% 区间。可比较指标按未舍入点估计加粗最优值，粗体不代表显著胜出。",10.8,gray)
    label(38,447,f"主检验   跨点 α = 1 的 Δ = {val('delta'):.4f}，区间 {ci('delta')} 全部高于 0。",14,teal,True)
    label(38,472,f"总方差 V = I + T = {val('V'):.4f}，偏差平方 B = {val('B'):.4f}。定点交换检验 p = {report['site_p']:.4f}，未触发 0.01 警戒线。",11.7)
    label(38,494,f"偏差平方中，沿目标方向的幅度不足占 {val('along')/val('B'):.1%}。训练规则和单次预算不变时，无限混合的误差估计为 {val('B'):.4f}。",11.7)
    label(38,516,"固定初值后的波动包括门顺序、查询、事件抽样、筛选和测量。有限样本下，接近零的方差估计可能略小于零。",11.5)
    label(38,538,"评分用两组独立的 64 个输入交叉计算全局核 1 − √(1 − F)，两端响应另取 1,024 个输入。精确模拟评分不参与学习。",11.5)
    label(38,560,f"目标平均分离度在原样本和重抽中最低为 {report['min_L']:.4f}，高于 0.00001。全部 16 对纳入。训练前两模型初值相同，误差为 1。",11.5)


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
        "每个事件的筛选次数服从均值为 2 的泊松分布。超过 120 次就拒绝。失败时 α = 0 记零，α = 1 换事件重试。",
        "全通过后对同一事件做正负移位各 4 次，每个事件最多用 128 份副本。移位成功率之差乘 |S|，再对 4 槽取平均。",
        "教师和学生作差，按特征加权并对 8 个查询取平均。每次更新一个门的四个系数，Adam 学习率 0.03。"]
    for i,s in enumerate(msgs):
        label(38,355+22*i,s,11.6)
    r = report["resources"]
    box(38,439,784,85,light)
    label(50,460,f"每条 4,194,304 次模拟读数，取最后一次完整更新。逆查询与 Bell 读出各 {r['inverse']:,} 次，含尾批 {r['tail']:,} 次。",11.5,ink,True)
    label(50,483,f"教师正向 {r['teacher']:,} 次，学生正向 {r['student']:,} 次。拒绝 {r['P_rejected']+r['Q_rejected']:,}，补抽 {r['P_retry']+r['Q_retry']:,}，单事件最多 {max(r['P_peak'],r['Q_peak'])} 次。",11.3)
    label(50,505,f"逻辑 CX 数量为教师 {r['teacher_cx']:,}，学生与查询逆 {r['student_cx']:,}，Bell 制备和解码 {r['bell_cx']:,}。超限丢弃为 0。",11.2)
    label(38,548,"生成时只用学生。先抽三维潜变量，按权重生成门角，执行一次正向线路。混合时先等概率抽取一个学生。",12,teal,True)
    label(38,569,f"数据来自 NATIVE-032 的开发教师，未用新教师确认。   development   /   runs/NATIVE-033/{RUN.name}/summary.json",10.3,gray)


def build():
    global c, report, pairs
    with Progress("Build + check report", 11) as bar:
        report, pairs = collect()
        bar.advance()
        for name, pages in [("results",[overview,detail,table,circuit]),("circuit",[circuit])]:
            c = Canvas(str(OUT/(name+".pdf")),pagesize=(W,H),invariant=True)
            c.setTitle("十比特局部 QDM 的误差与复训" if name=="results" else "十比特局部 QDM 的训练线路")
            c.setAuthor("NativeDrifting")
            for page in pages:
                page()
                c.showPage()
                bar.advance()
            c.save()
        texts = [p.extract_text() for p in PdfReader(OUT/"results.pdf").pages]
        assert len(texts) == 4 and texts[-1] == PdfReader(OUT/"circuit.pdf").pages[0].extract_text()
        for k in ("E","nested"):
            assert f"{val(k):.4f}" in texts[0]
        for a in arms:
            for k in ("J","E","nested","independent6","B","I","T","delta","D","R"):
                assert f"{val(k,a):.4f}" in texts[2]
        assert f"{report['resources']['inverse']:,}" in texts[-1] and "15 对" in texts[1]
        bar.advance()
        for i,name in enumerate(("overview","pairs","comparison","circuit"),1):
            subprocess.run(["pdftoppm","-png","-scale-to","1720","-f",str(i),"-l",str(i),
                            "-singlefile","results.pdf",name],cwd=OUT,check=True)
            bar.advance()


if __name__ == "__main__":
    build()
