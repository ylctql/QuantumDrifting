"""Rebuild the NATIVE-013 report, circuit and learning curves from the registered run."""
from collections import Counter
import json
from importlib.util import find_spec
import os
from pathlib import Path
import runpy
import shutil
from statistics import mean
import subprocess
import sys
import tempfile

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from pypdf import PdfReader, PdfWriter, Transformation


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
RUN = ROOT / "runs/NATIVE-013/49e89fb4a2342c8b"
style = runpy.run_path(str(OUT.parent/"NATIVE-005/build_report.py"))
W,H,M,WIDTH = [style[k] for k in ("W","H","M","WIDTH")]
text,rule,box,paragraph,heading,table = [style[k] for k in ("text","rule","rect","paragraph","heading","table")]
INK,MUTED,TEAL = [style[k] for k in ("INK","MUTED","TEAL")]
METHODS = ("physics","shadow","dense-ot","debiased-ot","qdm","mmd")
NAMES = dict(zip(METHODS,("物理拟合","经典影子","稠密 OT","去偏小批 OT","QDM 直接法","同核 MMD")))
FAMILIES = {"offset":"公共偏移","correlated":"相关单峰","domains":"双峰无序"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def draw_header(c,index,title):
    text(c,M,H-38,"NativeDrifting  /  有限副本模拟",10,True,TEAL)
    text(c,W-M-72,H-38,"NATIVE-013",10,color=MUTED)
    rule(c,M,H-48,W-M,H-48)
    text(c,M,H-88,title,23,True)
    rule(c,M,37,W-M,37)
    text(c,M,22,"可重放无序下的多体量子态系综    /    运行签名 49e89fb4a2342c8b",8.5,color=MUTED)
    text(c,W-M-25,22,f"{index} / 8",9,color=MUTED)


def stats(cells,method,threshold):
    arms = [c["methods"][method] for c in cells]
    vals = [a["thresholds"][str(threshold)] for a in arms]
    return dict(cost=mean(v["restricted_cost"][0] for v in vals),
                hits=sum(v["verified_hits"] for v in vals),rate=mean(v["success"][0] for v in vals),
                curve=[mean(v[0] for v in p) for p in zip(*(a["audit_joint_curve"] for a in arms))],
                plateau=Counter(a["convergence"] for a in arms),
                bill=[mean(x) for x in zip(*(v["mean_bill_at_hit_or_cap"] for v in vals))])


def marks(rows,cols):
    sets = [set() for row in rows]
    for col,fn in cols:
        end = fn(row[col] for row in rows)
        for i,row in enumerate(rows):
            if row[col]==end:
                sets[i].add(col)
    return sets


def circuit(c):
    height = 246
    box(c,0,0,WIDTH,height,"#F5FAF9",style["LINE"],4)
    text(c,12,height-23,"QDM 直接法   /   冻结当前学生分支",13,True,TEAL)
    text(c,12,height-43,"同一套读数分别用于教师源 P 与模型源 Q。每条线表示新制备的 n 自旋寄存器。",9.9)
    def wire(y,label,gate,readout):
        text(c,12,y-4,label,10,True)
        rule(c,142,y,336,y,INK,1)
        box(c,151,y-12,111,24,"#FFFFFF",TEAL,3)
        text(c,206.5,y-3.5,gate,10,True,TEAL,center=True)
        box(c,278,y-12,50,24,"#FFFFFF",MUTED,3)
        text(c,303,y-3.5,"测全零",9.5,center=True)
        text(c,342,y-3.5,readout,9.1)
    wire(177,"候选事件 Y 的 N 份","学生逆制备","N 次全部测得零时接受")
    text(c,12,151,"N 取自均值为 2 的泊松分布。限重放时预留两次移位读数。若筛选失败，在同一侧重抽。",9.5,color=MUTED)
    wire(118,"已接受 Y 的新副本","正移位学生逆制备","得到 0 或 1 的正移位读数")
    wire(82,"相同 Y 的另一副本","负移位学生逆制备","得到独立的负移位读数")
    rule(c,12,60,WIDTH-12,60)
    text(c,12,39,"同一坐标移位 ±π/2。各侧先取正负读数差，再用教师侧减模型侧，经 Adam 更新。",10)
    text(c,12,18,"推理时均匀抽一个学生分支，执行其制备线路。预测同一事件时复用分支并重新制备。",9.5,color=MUTED)


def report(c,s,lock,protocol):
    cells = s["cells"]
    selected = [v for k,v in cells.items() if "offset" not in k]
    threshold = s["threshold"]
    n = s["teachers"]*s["seeds"]*len(selected)
    arms = {m:stats(selected,m,threshold) for m in METHODS}
    draw_header(c,1,"复杂无序任务中，物理拟合最省教师调用")
    paragraph(c,109,"预先指定的主比较涵盖相关单峰和双峰无序，共 16 个条件。给定一次随机场配置，让两个不同自旋分别接受测量，考察模型能否预测两次都成功的概率。")
    rows = [[NAMES[m],a["cost"],a["hits"],a["rate"],a["curve"][-1]] for m,a in arms.items()]
    table(c,165,["方法","平均调用","通过 / 总次数","通过率","最终 RMSE"],
          [[name,f"{cost:,.0f}",f"{hits:,} / {n:,}",f"{rate:.2%}",f"{err:.5f}"] for name,cost,hits,rate,err in rows],
          [106,92,132,85,WIDTH-415],bolds=marks(rows,[(1,min),(2,max),(3,max),(4,min)]),row_h=27)
    paragraph(c,370,"平均调用按首次通过的预算点计算。两个连续预算点的误差均须不高于 0.0125，另用第三套探针复核。失败按 131,072 次计入。经典影子只交付预测，其余五种方法都可制备量子态。黑体为各数值列最优。",10)
    heading(c,453,"QDM 比三个主要对手多用了多少教师调用？")
    paired = []
    for m in ("dense-ot","debiased-ot","physics"):
        gap,lo,hi = s["primary"][m]["cost_difference"]
        dr = s["primary"][m]["success_difference"][0]
        paired.append([NAMES[m],f"+{gap:,.0f}",f"[+{lo:,.0f}, +{hi:,.0f}]",f"{100*dr:+.1f}"])
    table(c,472,["对手","平均多用","配对差的校正区间","通过率差（百分点）"],paired,
          [113,94,164,WIDTH-371],size=10,row_h=25)
    paragraph(c,588,"三项成本差的区间均高于零。教师分组配对、校正六项比较后，QDM 在这组预算内比三个对手都更费调用。开发规划中，最严格的小效应判据需要 "
              +f"{s['sample_size_plan']['unbounded_request']:,} 位教师，本轮达到预设上限 {s['teachers']} 位。",10.6)
    paragraph(c,665,"24 个条件每格有 192 位确认教师、每位 3 个配对种子。开发 288 个单元，正式确认 13,824 个配对单元。不同学生容量和重放权限复用教师，因此不能将所有行数当作独立教师数。",10.6)
    c.showPage()

    draw_header(c,2,"从 512 次到 131,072 次教师调用")
    paragraph(c,108,"每个点对应一次预算翻倍。纵轴为独立第三套探针上的平均误差，数值越低，联合概率预测越准。",10.5)
    heading(c,529,"最后一次预算翻倍")
    q=arms["qdm"]["curve"]
    paragraph(c,546,f"教师调用从 {s['budgets'][-2]:,} 增到 {s['budgets'][-1]:,} 时，QDM 的平均误差从 {q[-2]:.5f} 降到 {q[-1]:.5f}，下降了 {(1-q[-1]/q[-2]):.1%}。末档仍高于预设门槛 {threshold}。",11)
    heading(c,622,"如何读取误差门槛与阴影")
    paragraph(c,640,f"虚线表示预设 RMSE 门槛。曲线给出条件均值。正式通过率按单次运行判定，要求连续两档达标并通过独立复核。阴影先将同一教师编号的 {s['seeds']} 个种子及各复杂条件平均，再用 {s['teachers']} 个教师区组计算逐点 95% 区间。方法间的配对成本比较见第 1 页。",10.5)
    c.showPage()

    draw_header(c,3,"训练到上限时，QDM 的误差还在下降")
    paragraph(c,110,"下表仍取两个复杂无序任务的 16 个条件，等权汇总。误差来自独立第三面板，越低越好。最后一列按逐条件的最后两次预算翻倍判断。")
    raw = [[NAMES[m],*[arms[m]["curve"][i] for i in (-3,-2,-1)],arms[m]["plateau"]["仍在改善"]] for m in METHODS]
    table(c,160,["方法","32,768 次","65,536 次","131,072 次","仍在改善的条件"],
          [[a,f"{b:.5f}",f"{d:.5f}",f"{e:.5f}",f"{z} / 16"] for a,b,d,e,z in raw],
          [105,90,90,95,WIDTH-380],bolds=marks(raw,[(1,min),(2,min),(3,min)]),row_h=25)
    paragraph(c,350,"QDM 的最终平均误差仍高于 0.0125。把控制组算入后，它在全部 24 格都还有可辨别的改善。物理拟合 24 格都已达到预设平台。平台允许微小进步，规定最后两次翻倍改善的区间都落在 ±0.00125。",10.4)
    heading(c,433,"换教师与提高学生容量，分别产生了什么影响？")
    rows = []
    for label,predicate in [("公共偏移控制",lambda k:"offset" in k),("相关单峰",lambda k:"correlated" in k),
                ("双峰无序",lambda k:"domains" in k),("复杂组 / 4 分支",lambda k:"offset" not in k and "k4" in k),
                ("复杂组 / 8 分支",lambda k:"offset" not in k and "k8" in k)]:
        sub = [v for k,v in cells.items() if predicate(k)]
        rows.append([label,*[stats(sub,m,threshold)["rate"] for m in ("qdm","dense-ot","debiased-ot","physics")]])
    table(c,453,["条件","QDM","稠密 OT","去偏小批 OT","物理拟合"],
          [[name,*[f"{v:.2%}" for v in vals]] for name,*vals in rows],
          [124,82,91,108,WIDTH-405],bolds=[style["best"](r[1:],1,True) for r in rows],row_h=24)
    signals = [v["signal_rms"][0] for v in selected]
    paragraph(c,614,"同事件相关性确实存在。用真实单点均值、忽略相关性所留下的联合概率误差，在不同自旋数和复杂教师族中平均约 "
              +f"{min(signals):.4f} 至 {max(signals):.4f}，低于主门槛 0.0125。通过该门槛本身不足以说明已学准相关结构。",10.5)
    paragraph(c,692,"有真分布信息时，4 分支参考解在这四个复杂任务上的平均误差已低于门槛。增加至 8 个分支反而降低了 QDM 在固定调用预算内的通过率。参考解仅用于诊断表示能力。",10.5)
    c.showPage()

    draw_header(c,4,"教师如何重放，六种方法如何训练")
    paragraph(c,108,"从全 |+〉出发，经固定近邻 ZZ 层、全链 X 旋转，再施加含局部 Z 场及 ZZ 耦合的可变层。事件内固定场和耦合，每次测量重置并制备新态。扫描 4、6 自旋与 4、8 分支，每个事件可重放 12 次或自由重放。")
    c.saveState()
    c.translate(M,H-419)
    circuit(c)
    c.restoreState()
    heading(c,451,"共享预算与各法实际使用的信息")
    paragraph(c,468,"生成法共享学生线路、初值与逐坐标衰减 Adam。整批 OT 测量 K×K 个代价并指派，小批 OT 用独立学生自匹配去偏。MMD 使用相同指数核，拒绝的提案贡献零。模型选项在每条件 12 位开发教师上比较九档预算后锁定。",10.2)
    grid = protocol["candidates"]["qdm"]
    counts = Counter(v["qdm"] for v in lock["choices"].values())
    picked = "、".join(f"{grid[i]['rate']:.3g}/{grid[i]['shots']} 读数（{v} 格）" for i,v in sorted(counts.items()))
    paragraph(c,542,"QDM 选中的学习率与每行样本数为 "+picked+"。两类复杂任务的 16 格全部选中自由混合权重物理拟合。物理拟合知道正确的线路、25 个公开中心和扰动规律，利用同一事件的两个局部测量全链位串拟合权重。",10.2)
    heading(c,631,"达标或封顶时最后完整更新的平均资源")
    resources = [[NAMES[m],*[f"{arms[m]['bill'][i]:,.0f}" for i in (2,1,4)]] for m in METHODS]
    table(c,647,["方法","新抽教师事件","学生源读数","学生逆制备"],resources,[135,124,126,WIDTH-385],row_h=18,size=9)
    c.showPage()

    draw_header(c,5,"24 个条件的平均教师调用次数")
    paragraph(c,107,"均值包含未达标实例，按同一上限计费。表中每行有 576 次配对运行，黑体为该行调用最低的方法。R 是每个教师事件的重放上限。",10.2)
    rows,emphasis = [],[]
    order = ("qdm","dense-ot","debiased-ot","mmd","physics","shadow")
    for spins in ("n4","n6"):
        for family,fname in FAMILIES.items():
            for k in (4,8):
                for r in ("12","free"):
                    cell = cells[f"{spins}-{family}-k{k}-r{r}"]
                    vals = [cell["methods"][m]["thresholds"][str(threshold)]["restricted_cost"][0] for m in order]
                    lab = f"{spins[1:]} / {fname} / {k} / "+("自由" if r=="free" else r)
                    rows.append([lab,*[f"{v:,.0f}" for v in vals]])
                    emphasis.append(style["best"](vals,1))
    table(c,152,["自旋 / 教师 / K / R","QDM","稠密 OT","小批 OT","MMD","物理拟合","影子"],
          rows,[112,65,66,67,61,70,WIDTH-441],bolds=emphasis,row_h=22,size=8.9)
    paragraph(c,724,"完整逐格通过率、三档阈值、九档学习曲线及区间见同一签名目录下的 comparison.md 与 comparison.json。",9.8)
    c.showPage()

    for index,family in enumerate(FAMILIES.values(),start=6):
        draw_header(c,index,f"{family}的逐条件对照")
        paragraph(c,107,"每行固定学生分支数和重放权限，左右两列分别为 4 和 6 自旋。三个教师族使用相同坐标范围，可直接比较误差大小。",10.5)
        c.showPage()


def embed_figures(layout,figures,output):
    writer=PdfWriter(clone_from=layout)
    charts=PdfReader(figures)
    if len(writer.pages)!=8 or len(charts.pages)!=4:
        raise ValueError("Incomplete report layout or figure set")
    for chart,(page,bottom) in zip(charts.pages,[(2,H-495),(6,H-730),(7,H-730),(8,H-730)],strict=True):
        if abs(float(chart.mediabox.width)-WIDTH)>.01:
            raise ValueError("Unexpected chart width")
        writer.pages[page-1].merge_transformed_page(chart,Transformation().translate(M,bottom))
    writer.write(output)


def main():
    for alias,name in (("Deng","Deng.ttf"),("DengBold","Dengb.ttf")):
        pdfmetrics.registerFont(TTFont(alias,str(Path(os.environ["WINDIR"])/"Fonts"/name)))
    s,lock = [read(RUN/name) for name in ("comparison.json","configuration-lock.json")]
    protocol = read(ROOT/"research/protocols/NATIVE-013.json")
    if len(s["cells"])!=24 or lock["sample_size"]!=s["sample_size_plan"]:
        raise ValueError("Unexpected run or incomplete table")
    with tempfile.TemporaryDirectory(dir=OUT) as folder:
        tmp = Path(folder)
        plot_python=sys.executable if find_spec("matplotlib") and find_spec("scipy") else shutil.which("python")
        if not plot_python:
            raise RuntimeError("Place the project's plotting Python on PATH.")
        subprocess.run([plot_python,"-B","-X","utf8",str(OUT/"learning_curves.py"),"--out",str(tmp)],check=True)
        c = Canvas(str(tmp/"layout.pdf"),pagesize=(W,H),invariant=1)
        c.setTitle("无序多体态生成的独立对照结果")
        report(c,s,lock,protocol)
        c.save()
        embed_figures(tmp/"layout.pdf",tmp/"learning-curves.pdf",tmp/"disorder-results.pdf")
        c = Canvas(str(tmp/"direct-circuit.pdf"),pagesize=(WIDTH,246),invariant=1)
        c.setTitle("无序多体态实验的 QDM 直接测量线路")
        circuit(c)
        c.showPage()
        c.save()
        subprocess.run(["pdftoppm","-scale-to","1300","-singlefile","-png",str(tmp/"direct-circuit.pdf"),
                        str(tmp/"direct-circuit")],check=True)
        for name in ("direct-circuit.pdf","direct-circuit.png","learning-curves.pdf","learning-curves.png","disorder-results.pdf"):
            (tmp/name).replace(OUT/name)


if __name__=="__main__":
    main()
