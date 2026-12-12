"""Rebuild the NATIVE-020 archive after research/budget_curves.py verify --device cuda."""
from collections import Counter, defaultdict
from pathlib import Path
from math import log2
from hashlib import sha256
import json
import os
import subprocess
from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfbase.ttfonts import TTFont
from pypdf import PdfReader

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
RUN = ROOT/"runs/NATIVE-020/e18d24155899cd92"
read = lambda f: json.loads(f.read_text(encoding="utf-8-sig"))
digest = lambda x: sha256(json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
data = read(RUN/"summary.json")
status = read(RUN/"status.json")
points = data["points"]
spec = read(ROOT/"research/protocols/NATIVE-020.json")
assert data["signature"] == digest(read(RUN/"manifest.json")) == read(ROOT/"research/notes/NATIVE-020-ready.json")["signature"]
assert [p["cap"] for p in points] == status["completed"] == spec["budgets"]
assert status["verified"] and status["state"] == data["status"] == "limit" and data["prediction_met"]
last = points[-1]
Q, O = "qdm", "ot"
stats = last["suite"]
rel = lambda x: -x["gap"]/x[O]
wins = lambda p: sum(v["gap"] < 0 for v in p["cells"].values())
names = {"bank-2q":"四条固定 Ising 线路 · 2 比特", "bank-3q":"四条固定 Ising 线路 · 3 比特",
         "pauli-2q":"相关 Pauli 噪声 · 2 比特", "pauli-4q":"相关 Pauli 噪声 · 4 比特",
         "phase-1q":"连续相位噪声 · 1 比特", "control-2q":"连续 Ising · 2 比特",
         "control-4q":"连续 Ising · 4 比特", "mixed-2q":"XX / ZZ 混合噪声 · 2 比特",
         "exchange-4q":"随机场 Heisenberg · 4 比特", "exchange-6q":"随机场 Heisenberg · 6 比特"}
bills = {k:Counter() for k in (Q,O)}
diff = defaultdict(float)
for f in (RUN/str(last["cap"])).glob("*.json"):
    receipt = read(f)
    row = receipt["row"]
    assert receipt["sha256"] == digest([data["signature"], f.stem, last["cap"], row])
    cell, teacher, replica, k, _, rule, opt = f.stem.split("-")
    diff[cell, teacher] += sum(row["scores"])*(1 if rule==Q else -1)/8
    b, e = bills[rule], row["executed"]
    for field in ("teacher","student","inverse","student_cx","bell_cx","rejected"):
        b[field] += e[field]
    b["peak"] = max(b["peak"], e["max_replay"])
    b["opened"] += e["handles"][0]
    b["updates"] += row["updates"]
    b["paths"] += 1
    b["tail"] += e["inverse"]-row["paid"]["inverse"]
for k,b in bills.items():
    assert b["paths"] == 320 and b["inverse"] == 320*last["cap"] == b["teacher"]+b["student"]
    assert all(b[m] == last["cost"][k][m] for m in ("teacher","student","rejected","updates"))
assert len(diff) == 80
W,H=1000,600
ink, muted, linec, paper = "#102C42", "#496578", "#D7E2EA", "#F1F6F9"
teal, orange, white = "#00786D", "#BA5319", "#FFFFFF"
for family,name in [("R","msyh.ttc"),("B","msyhbd.ttc")]:
    pm.registerFont(TTFont(family,str(Path(os.environ["WINDIR"])/"Fonts"/name)))

def text(x,y,s,size=15,col=ink,b=False,a="l",limit=0):
    face = "B" if b else "R"
    assert all(ord(h) in pm.getFont(face).face.charWidths for h in s), s
    w=pm.stringWidth(s,face,size)
    if limit and w>limit:
        assert w<limit*1.15,(s,w,limit)
        size *= limit/w
        w=limit
    x-=w*{"l":0,"c":.5,"r":1}[a]
    assert x>=0 and x+w<W+1,(x,w,s)
    c.setFillColor(HexColor(col))
    c.setFont(face,size)
    c.drawString(x,H-y,s)

def line(x,y,u,v,color=linec,lw=1):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(lw)
    c.line(x,H-y,u,H-v)

def rect(x,y,w,h,col):
    c.setFillColor(HexColor(col))
    c.rect(x,H-y-h,w,h,stroke=0,fill=1)

def dot(x,y,r,col):
    c.setFillColor(HexColor(col))
    c.circle(x,H-y,r,stroke=0,fill=1)

def header(label,title,sub):
    text(44,35,"NATIVE-020    /    "+label,13,teal,True)
    text(956,35,"共享方案 A    ·    有限读数模拟    /    开发初筛",13,muted,False,"r")
    text(43,78,title,28,ink,True,limit=915)
    text(44,110,sub,16,muted,limit=916)

def foot(s):
    line(44,548,956,548)
    text(44,575,s,13,muted,limit=910)

def overview():
    header("总测量预算","低预算时 OT 误差更低，约 13 万次时两者接近",
           f"从 19.7 万次开始，后续每个检查点都是 QDM 误差更低。最高预算下，QDM 比 OT 低 {rel(stats):.1%}。")
    x=lambda p: 103+log2(p["cap"]/points[0]["cap"])*122
    y=lambda s: 463-(s-.20)*1120
    text(45,155,"平均分布误差（越低越好）",15,ink,True)
    for j in range(6):
        v=.20+.05*j
        line(103,y(v),835,y(v))
        text(87,y(v)+5,f"{v:.2f}",14,muted,False,"r")
    for p in points[::2]:
        u=x(p)
        line(u,468,u,475,muted)
        text(u,496,f"{p['cap']/1e4:.2f}",14,muted,False,"c")
    text(469,530,"每条轨迹的总测量次数（万次，相邻刻度翻倍）",15,muted,False,"c")
    cross=points[4]
    cx=x(cross)
    c.setDash(4,4)
    line(cx,184,cx,462,"#92AAB6",1.2)
    c.setDash()
    text(cx,154,"13.11 万次",16,ink,True,"c")
    text(cx,175,f"两者仅差 {abs(cross['suite']['gap']):.4f}",14,muted,False,"c")
    for k,color in ((O,orange),(Q,teal)):
        for p,r in zip(points,points[1:]):
            line(x(p),y(p["suite"][k]),x(r),y(r["suite"][k]),color,3.3)
        for p in points:
            u,v=x(p),y(p["suite"][k])
            if k==O:
                rect(u-4.3,v-4.3,8.6,8.6,color)
            else:
                dot(u,v,5,color)
        v=y(stats[k])
        text(853,v+5,k.upper(),17,color,True)
        text(853,v+26,f"{stats[k]:.4f}",16,color,True)
    text(675,320,"OT 后期在 0.30 附近波动",15,orange,True,"c")
    text(655,387,"QDM 继续下降，幅度逐渐变小",15,teal,True,"c")
    foot("教师和学生测量都计入预算。每个点汇总 6 类 10 项任务，两档模型容量等权。线段只连接已记录的模拟结果。")

def table(labels, edges, rows, y0, step):
    rect(44,y0,912,step,ink)
    for j,(s,x) in enumerate(zip(labels,edges)):
        text(x,y0+.69*step,s,13,white,True,"l" if not j else "r")
    for i,(vals,bold) in enumerate(rows):
        top=y0+(i+1)*step
        if i%2==0:rect(44,top,912,step,paper)
        for j,(s,x) in enumerate(zip(vals,edges)):
            text(x,top+.69*step,s,13.5,ink,j in bold,"l" if j==0 else "r")

def score_fields(r):
    return [f"{r[Q]:.4f}",f"{r[O]:.4f}",f"{r['gap']:+.4f}",f"[{r['low']:+.4f}, {r['high']:+.4f}]"]

def best(r):
    return [i+1 for i,k in enumerate((Q,O)) if r[k]==min(r[Q],r[O])]

def timeline():
    header("13 个检查点","从 196,608 次起，两档容量都是 QDM 领先",
           "131,072 次时，K=4 偏向 QDM，K=8 偏向 OT。两档合在一起看，平均差很小。")
    rows=[]
    for p in points:
        r=p["suite"]
        rows.append(([f"{p['cap']:,}",*score_fields(r),f"{rel(r):+.1%}",f"{wins(p)}/10"],best(r)))
    table(["测量次数","QDM","OT","QDM 减 OT","配对差 95% 区间","QDM 降幅","QDM 领先项"],
          [55,235,335,475,674,802,944],rows,133,25)
    text(44,511,"粗体标记同档更低的平均误差。降幅以 OT 为分母，负值表示 QDM 误差更高。",15,muted)
    text(44,536,"首档已经过训练。试验未保存零次测量的评分，也未在两个检查点之间补算结果。",14,muted)
    foot("配对以教师为单位。区间只描述各档的不确定性，未对多档查看做校正。")

def tasks():
    n=sum(t["high"]<0 for t in last["cells"].values())
    header("最高预算","10 项任务的平均误差都更低，其中 3 项仍难分高下",
           f"每条轨迹测量 {last['cap']:,} 次。分开看 80 位教师，QDM 在 {sum(v<0 for v in diff.values())} 位上误差更低。")
    rows=[]
    for name,label in names.items():
        v=last["cells"][name]
        rows.append(([label,*score_fields(v),f"{rel(v):+.1%}"],best(v)))
    table(["任务（每项 8 位教师）","QDM","OT","QDM 减 OT","配对差 95% 区间","QDM 降幅"],
          [55,390,493,620,818,943],rows,138,29)
    text(44,490,f"{n} 项的差值区间全部低于零。三比特固定 Ising 和两项 Pauli 的区间跨过零。",15,ink,True)
    text(44,521,"连续 Ising 的两项降幅都超过 77%。随机场 Heisenberg 上也有改善，但两法的绝对误差仍然较大。",15,muted)
    foot("每位教师先平均两次训练、两档容量与两份评分面板。总体均值先在同一类内平均，再给六类相同权重。")

def accounting():
    header("测量开销与停止条件","总测量次数相同，QDM 用的教师测量更少",
           "QDM 约一半测量花在学生参考线路上。OT 全部测量都调用教师。两种方法每次测量都调用一次学生逆线路。")
    rows=[]
    for key,label in [("inverse","总测量次数"),("teacher","教师测量"),("student","冻结学生测量"),
                      ("tail","未完成更新的尾批读数"),("updates","完整更新"),("opened","教师事件句柄"),
                      ("peak","单教师事件最大重放次数"),("rejected","筛选拒绝的候选数"),
                      ("student_cx","学生正向和逆向 CX"),("bell_cx","Bell 制备与读出 CX")]:
        rows.append(([label,*[f"{bills[k][key]:,}" for k in (Q,O)]],[]))
    table(["累计资源","QDM","OT"],[55,372,515],rows,140,28)
    # Keep the resource table confined to the left column.
    rect(532,140,426,312,white)
    for i,(title,detail) in enumerate([
        ("两法各 320 条轨迹","每条最多 2,097,152 次，累计约 13.42 亿次。"),
        ("总测量相同，运行代价仍可能不同","两法的重放次数、事件数和线路操作量不同。"),
        ("未计入教师的完整 CX 成本","交换演化是黑盒，无法给出统一的教师门数。"),
        ("未提前停止","最后翻倍后，QDM 误差仍下降 0.00553。")]):
        y=165+76*i
        text(560,y,title,16,ink,True)
        text(560,y+26,detail,14,muted,limit=395)
    text(44,482,"从 524,288 次起，同时比较上一档和半预算档。两法的平均误差及差值变化都要在 0.005 以内。",15)
    text(44,510,"分容量、分任务的上限分别为 0.01、0.025。连续两档全部满足才停。本次未触发，完整跑到预算上限。",15)
    foot("QDM 末档误差只比前一档低约 0.0008。后期收益已变小，现有数据无法确定继续加预算会带来多少提升。")

def circuit():
    header("共享线路与训练","两种方法训练同一类生成器，更新方式不同",
           "部署时新抽三维均匀噪声 z，用同一组权重 W 算出所有门角。固定 W 和 z，就可以在不同输入上重放。")
    def gate(u,v,label,w=66,color=teal):
        rect(u-w/2,v-16,w,32,color)
        text(u,v+5,label,14,white,True,"c")
    text(45,148,"生成器示例  /  两比特开放链，一层如下，连续执行两层",15,teal,True)
    for i,v in enumerate([185,243]):
        text(53,v+5,f"q{i}",15,ink,True)
        line(90,v,648,v,ink,1.5)
        for u,label in [(154,"RX"),(271,"RZ")]:
            gate(u,v,label)
    for u in [357,572]:
        line(u,185,u,243,ink,1.5)
        dot(u,185,5,ink)
        dot(u,243,11,ink)
        dot(u,243,9,white)
        line(u-9,243,u+9,243,ink,1.3)
        line(u,234,u,252,ink,1.3)
    gate(465,243,"RZ")
    text(465,207,"相邻 RZZ",13,muted,False,"c")
    text(679,183,"三维输入映射成 K 个余弦特征。",14)
    text(679,211,"K = 4 或 8，门角为特征乘 W。",14)
    text(679,239,"两层共 K × (6n - 2) 个可训练参数。",14)
    line(44,275,956,275)
    text(45,307,"一次训练测量  /  两个 n 比特寄存器，制备 n 对 Bell 态",15,teal,True)
    for v,label in [(345,"系统"),(392,"参考")]:
        text(45,v+5,label,14)
        line(94,v,839,v,ink,1.5)
    for u in [162,656]:
        rect(u-51,329,102,79,ink)
    for u,label in [(162,"Bell 制备"),(656,"Bell 逆变换")]:
        text(u,374,label,14,white,True,"c")
    gate(320,345,"源正向",115)
    gate(496,345,"查询逆向",119)
    for v in (345,392):
        gate(818,v,"Z 基测量",108,orange)
    text(45,438,"源取教师或冻结学生。全局读出要求所有位为零，局部读出只检查随机一对。拒绝的候选同样计费。",14)
    text(45,470,"QDM",14,teal,True)
    text(112,470,"两侧分别按泊松分布抽筛选次数，均值为 2。全通过才保留。同一候选的正负移位成功数之差除以 g 的平方。",13.5,limit=845)
    text(45,499,"OT",14,orange,True)
    text(112,499,"按教师匹配表做一对一分配，匹配后的正负移位成功数之差除以 2g。每个移位用 g = 32 / 批量 个读数。",13.5,limit=845)
    text(45,528,"更新",14,ink,True)
    text(112,528,"QDM 每侧每条查询取 g 个通过筛选的候选，求和后教师侧减学生侧。两法均移位 ±π/2，按批平均并回传到 W。",13.5,limit=845)
    foot("推理只执行上半图。Bell 态制备、筛选、测量和 Adam 更新只用于训练。")

def scope():
    header("复核与范围","更大的共享模型也保留了 QDM 的后期优势",
           "K 是生成器使用的特征数。每种方法在同一任务、同一容量下使用配对的初始权重。")
    rows=[]
    for p in (points[4],points[5],last):
        for k in ("4","8"):
            v=p["capacity"][k]
            rows.append(([f"{p['cap']:,}   /   K = {k}",*score_fields(v),f"{rel(v):+.1%}"],best(v)))
    table(["测量次数与容量","QDM","OT","QDM 减 OT","配对差 95% 区间","QDM 降幅"],
          [55,340,445,592,811,944],rows,135,27)
    for j,s in enumerate([
        "这轮用 80 位新开发教师和 640 条轨迹。预设的先落后、后领先且最后两档仍领先的预测得到支持。",
        "沿用 NATIVE-014 按教师预算选出的配置。学习率为 0.03 或 0.15，批量为 4 或 8，没有按新总预算重新调参。",
        "训练只看有限次 Bell 读数。评分用独立精确模拟，每位教师两份固定面板，每份 1,024 个事件，四比特连续 Ising 为 512 个。",
        "分布误差取两倍跨源平均距离，减去两侧去对角平均距离，再除以教师离散度。距离为一减过程保真度后开平方。",
        "差值区间采用配对教师均值及自由度 7 的 t 分位数。这里是开发初筛，没有用独立确认数据，也没有测量真实量子硬件。",
        f"数据来自 runs/NATIVE-020/{RUN.name}/summary.json。已核验 8,320 份收据，所有档位均齐全。"]):
        text(44,359+j*33,s,14,ink if j<2 else muted,limit=910)
    foot("完整协议见 research/cards/NATIVE-020.md，配置和种子见 research/protocols/NATIVE-020.json。")

def write(name, pages):
    global c
    c=Canvas(str(OUT/(name+".pdf")),pagesize=(W,H),invariant=True)
    c.setTitle("NATIVE-020 共享生成器的等总测量预算比较")
    for fn in pages:
        fn()
        c.showPage()
    c.save()

def build():
    write("results",[overview,timeline,tasks,accounting,circuit,scope])
    write("circuit",[circuit])
    for doc,png in [("results","curve"),("circuit","circuit")]:
        subprocess.run(["pdftoppm","-f","1","-l","1","-singlefile","-scale-to","1800","-png",doc+".pdf",png],
                       cwd=OUT,check=True)
    pages=[p.extract_text() for p in PdfReader(OUT/"results.pdf").pages]
    assert len(pages)==6
    for p in points:
        assert f"{p['cap']:,}" in pages[1]
        assert all(v in pages[1] for v in score_fields(p["suite"]))
    for v in last["cells"].values():
        assert all(t in pages[2] for t in score_fields(v))
    for b in bills.values():
        for k,v in b.items():
            if k!="paths":
                assert f"{v:,}" in pages[3]
    for p in (points[4],points[5],last):
        for v in p["capacity"].values():
            assert all(t in pages[5] for t in score_fields(v))
    assert "Bell" in pages[4] and "RZZ" in pages[4]
    print("Verified 13 checkpoints, 10 tasks, 6 capacity rows, resource counts and circuit labels.")

if __name__=="__main__":
    build()
