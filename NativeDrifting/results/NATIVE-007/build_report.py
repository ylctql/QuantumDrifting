"""Render the external suite's decision, scores, costs and circuit from its verified summary."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from statistics import mean

from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas


OUT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("previous_report",OUT.parent/"NATIVE-006/build_report.py")
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
style = previous.style
M,H,W,WIDTH = style.M,style.H,style.W,style.WIDTH
TASKS = {"mpe6":"六比特三簇","ring2":"双比特相位环","xxz4":"四自旋 XXZ"}
ARMS = {"move":"只移动","mass":"只调比例","joint":"联合"}
CASES = {"reference-structured":"参考 · 结构","reference-haar":"参考 · 随机",
         "shift-structured":"变化 · 结构","shift-haar":"变化 · 随机"}
SOURCE_NOTES = {
    "mpe6": "参考源围绕全零、全一和 GHZ 三个中心按 40/40/20 取样，局部转角标准差为 0.05。变化源扰动三个中心，稀有簇占 4% 至 15%，宽度为 0.10 至 0.22。",
    "ring2": "参考源在纠缠态相位环上均匀取样。变化源在随机方向附近集中，相位服从 von Mises 分布，浓度为 1.2 至 3。结构初值沿环等角放置六个分支。",
    "xxz4": "TensorFlow Quantum 态库含 76 个周期 XXZ 精确基态，Δ 为 0.30 至 1.80。按连续四点划段隔离训练与评分。变化源把低 Δ 区占比改为 10% 至 30% 或 70% 至 90%。"}


def page(c,i,title):
    style.text(c,M,H-38,"NativeDrifting   /   外部基准确认",10,True,style.TEAL)
    style.text(c,W-M-72,H-38,"NATIVE-007",10,color=style.MUTED)
    style.rule(c,M,H-47,W-M,H-47)
    style.text(c,M,H-88,title,23,True)
    style.rule(c,M,37,W-M,37)
    style.text(c,M,22,"分支位置与生成比例   /   有限副本模拟",9,color=style.MUTED)
    style.text(c,W-M-21,22,f"{i} / 7",9,color=style.MUTED)


FIG_H = 326


def circuit(c):
    text, rect, rule = style.text, style.rect, style.rule
    rect(c, 0, 0, WIDTH, FIG_H, "#F7FAFA", style.LINE, 5)
    text(c, 14, 301, "量子筛选、经典更新与单次制备", 16, True)
    text(c, 14, 278, "冻结查询分支 i。目标侧 P 从训练池抽 Y，模型侧 Q 按当前分支概率抽 Y。", 10.4)

    def wire(y, label, gates, note):
        text(c, 14, y-3, label, 9.6, True)
        rule(c, 99, y, 324, y, style.INK, 1.1)
        for x, w, name in gates:
            rect(c, x, y-11, w, 22, style.PAPER, style.TEAL, 3)
            text(c, x+w/2, y-3, name, 9.4, True, style.TEAL, center=True)
        text(c, 330, y-3, note, 9.2)

    wire(250, "筛选  |Y〉副本", [(109,71,"查询逆线路"),(206,81,"计算基测量")],
         "全部测得零则通过，记首次结果")
    text(c, 14, 222, "每个候选抽 N ~ Poisson(2)，重复 N 次。N 为零直接通过。只调比例用完首次记录即结束本次筛选。", 9.4)
    wire(193, "切向  |Y〉新副本", [(102,63,"查询逆线路"),(172,66,"切向基旋转"),(246,56,"测量")],
         "读数为 +1、-1 或 0")
    text(c, 14, 166, "需要移动时，同侧失败重抽，接受后重制备一份锚点。联合对照同时保留首次筛选和切向读数。", 9.4)
    rule(c, 14, 153, WIDTH-14, 153)
    mid = WIDTH/2
    for x, title, line1, line2, color in (
        (14, "通用任务  /  只移动态", "切向分量取 (P 侧均值 - Q 侧均值)/2。", "更新各制备线路，保留均匀概率。", style.TEAL),
        (mid+4, "已给候选态  /  只调比例", "w 取 P 侧首次通过率减 Q 侧首次通过率。", "固定线路，令 q 乘 exp(ηw) 后归一化。", style.PLUM)):
        rect(c, x, 76, mid-18, 65, style.PAPER, style.LINE, 4)
        text(c, x+8, 123, title, 11.2, True, color)
        text(c, x+8, 102, line1, 9.6)
        text(c, x+8, 85, line2, 9.6)
    text(c, 14, 57, "推理时抽取一个标签 z，按该分支的概率选择线路。", 10, True)
    wire(29, "输出  |0…0〉", [(133,135,"分支制备线路 U(z)")], "输出 U(z)|0…0〉，制备一次")


def diagnostics(c, report, diag):
    page(c, 6, "只调比例时，还有多少误差能降？")
    style.paragraph(c,110,"事后机制分析重放相同的 347 个确认实例。实际降幅是均匀初始误差减去末档只调比例的误差。把每个留出目标态都分给最近的固定分支，可得到这组分支在该评分集上的最低匹配误差，从而计算最大可降幅。")
    rows = []
    for key, name in TASKS.items():
        for setting, label in (("structured","结构"),("haar","随机")):
            entries = [diag["tasks"][key][f"{v}-{setting}"] for v in ("reference","shift")]
            for entry in entries:
                if entry["n"] != report["tasks"][key]["n"]:
                    raise ValueError("Diagnostic instance counts differ")
            rows.append([name,label,*[f"{e['means'][m]:.4f}" for e in entries for m in ("gain","headroom")],
                         *[f"{e['gain_over_001']}/{e['n']}" for e in entries]])
    style.table(c,197,["任务","初值","参考实降","参考上限","变化实降","变化上限","参考达标","变化达标"],rows,
                [85,42,65,65,65,65,64,WIDTH-451],size=9.7,row_h=27)
    style.paragraph(c,399,"达标指实际降幅严格超过 0.01，分母为本组独立实例数。上限使用留出真值，仅供解释。相位环的目标集中到局部时，已有结构覆盖该区域，模型只需调整各分支出现的次数。")
    style.heading(c,489,"随机起步的 XXZ 还有改善空间")
    d = diag["tasks"]["xxz4"]["reference-haar"]["means"]
    scores = [d[k] for k in ("initial","observed","min_train_mmd","train_ot")]
    style.table(c,507,["比例的确定方式","最大分支平均占比","留出匹配误差"],
        [["初始均分","16.7%",f"{d['initial']:.4f}"],
         ["正式有限副本训练","未记录",f"{d['observed']:.4f}"],
         ["精确优化训练核差异（MMD）",f"{d['max_weight_mmd']:.1%}",f"{d['min_train_mmd']:.4f}"],
         ["用训练态矢直接优化匹配误差",f"{d['max_weight_train_ot']:.1%}",f"{d['train_ot']:.4f}"]],
        [224,142,WIDTH-366],bolds=[{2} if x==min(scores) else set() for x in scores],size=10,row_h=24)
    style.paragraph(c,645,"这组 92 个实例中，原训练接近其核目标的最优解，而匹配误差更偏好集中概率。后两行额外使用精确训练态矢，只用于定位原因。黑体标出表内最低误差。")
    style.paragraph(c,716,"全部条件的均值、四分位数和计算脚本见同目录 mass-diagnostics.json 与 analyze_mass.py。")
    c.showPage()


def closeout(c, earlier):
    page(c,7,"从早期受控对照到项目算法")
    style.paragraph(c,112,"前一轮 NATIVE-006 共 1,324 个正式配对、3,972 次训练。下表按各任务预先指定的主指标比较，同一行数值越小越好。百分点和匹配误差分别解读。")
    selections = [(k, previous.PRIMARY[k], "比例（百分点）" if previous.PRIMARY[k]=="mass_error"
                   else "分布匹配") for k in previous.TASKS]
    previous.scores_table(c,179,earlier,selections)
    count = earlier["tasks"]["aligned"]["basis_count"]
    style.paragraph(c,327,f"正交双态的测量基已知时，直接计数仅使用 {count['P_copies']} 份目标副本，平均比例误差为 {100*count['scores']['mass_error']:.2f} 个百分点。该信息条件也应提供给同场比较的基线。")
    style.heading(c,425,"根据任务提供的信息确定训练方式")
    rows = [["候选态未知","等概率生成，学习各分支位置","通用模型"],
            ["训练前明确给定候选态","固定这些候选态，仅估计生成概率","固定支持模型"],
            ["检验两种更新各自的作用","共享初值与预算，同时比较三种方法","研究消融"]]
    style.table(c,443,["训练前已知的信息或目标","算法操作","使用场景"],rows,
                [154,233,WIDTH-387],size=10,row_h=30)
    style.paragraph(c,587,"项目入口 model.py 通过 support 显式接收已给候选态。通用入口沿用 12 个等权分支、20 万目标副本的直接法。固定支持接口默认每分支每侧 12 次首次提案，总上限 96,000 份 P+Q。第 2 至 4 页报告的是六分支、各任务冻结预算的正式对照。")
    style.paragraph(c,683,"对外比较前固定任务条件与模型选择，给强基线相同先验及可用副本。此处的证据来自有限副本模拟。早期收据位于 NATIVE-006/cdf54e6a3a84c9d7，本轮收据位于 NATIVE-007/d05127854a6acd20。")
    c.showPage()


def render(report,plan,dest,sig,poppler):
    if {k:v["n"] for k,v in report["tasks"].items()} != {k:v["n"] for k,v in plan["tasks"].items()}:
        raise ValueError("Report does not match the locked instance counts")
    for alias,name in (("Deng","Deng.ttf"),("DengBold","Dengb.ttf")):
        pdfmetrics.registerFont(TTFont(alias,str(Path(os.environ["WINDIR"])/"Fonts"/name)))
    with tempfile.TemporaryDirectory(dir=dest) as temp:
        tmp = Path(temp)
        report_name = "position-and-mass.pdf"
        figure = "training-and-inference"
        c = Canvas(str(tmp/report_name),pagesize=A4,invariant=1)
        c.setTitle("量子漂移生成器：分支位置与生成概率的对照实验")
        page(c,1,"量子态位置与生成概率的对照实验")
        style.heading(c,128,report["decision"])
        n = sum(d["n"] for d in report["tasks"].values())
        style.paragraph(c,149,f"三项外部基准共 {n:,} 个独立确认实例、{12*n:,} 次正式训练。每个实例内，参考与变化两种分布、结构与随机两类初值等权平均。误差越小越好，按未舍入均值将三种训练方法中的最优项加黑，完全相等时并列。")
        averages, marks = [], []
        for key,name in TASKS.items():
            task = report["tasks"][key]
            vals = [mean(row["arms"][a]["metrics"]["ot"] for row in task["conditions"].values()) for a in ARMS]
            averages.append([name,task["n"],*[f"{v:.4f}" for v in vals]])
            marks.append(style.best(vals,2))
        style.table(c,217,["任务","独立实例","只移动态","只调比例","联合更新"],averages,
                    [129,84,100,100,WIDTH-413],bolds=marks,size=10.8,row_h=28)
        style.heading(c,377,"联合更新能多降低多少误差？")
        rows = []
        for key,name in TASKS.items():
            for a,z in report["tasks"][key]["primary"].items():
                lo,hi = z["ci"]
                rows.append([name,ARMS[a],z["n"],f"{z['delta']:+.4f}",f"[{lo:+.4f}, {hi:+.4f}]",
                             f"{z['joint_wins']}/{z['n']}",z["verdict"]])
        style.table(c,395,["任务","对照","实例","改善","同时区间","胜出","判断"],rows,
                    [80,65,47,65,119,65,WIDTH-441],size=9.6,row_h=25)
        style.paragraph(c,591,"改善量等于对照误差减联合误差。正数表示联合更准。实用门槛为 ±0.01。六个主比较和 24 个分条件比较的双侧配对 t 区间分别分配 0.04 和 0.01 家族错误率（Bonferroni 校正）。胜出次数仅按差值正负计。")
        style.paragraph(c,668,"三项任务的联合更新相对只移动均未确认超过 0.01。按结构起步时，六种源条件均以只调比例的平均误差最低。通用模型保留等权移动，训练前给定候选态时单独训练比例。")
        style.paragraph(c,745,f"签名 {sig}。48 个开发实例仅用于设计与定数。",9.3,14)
        c.showPage()
        for i,(key,name) in enumerate(TASKS.items(),2):
            page(c,i,name)
            task = report["tasks"][key]
            style.paragraph(c,109,f"正式实例 {task['n']} 个。{SOURCE_NOTES[key]}",10.4,15)
            rows,marks,details,matched_marks,contrasts = [],[],[],[],[]
            for k,label in CASES.items():
                d = task["conditions"][k]
                vals = [d["arms"][a]["metrics"]["ot"] for a in ARMS]
                rows.append([label,*[f"{v:.4f}" for v in [d["initial"],*vals,d["real_real"]]]])
                marks.append(style.best(vals,2))
                for a,z in d["comparisons"].items():
                    lo,hi=z["ci"]
                    contrasts.append([label,ARMS[a],f"{z['delta']:+.4f}",f"[{lo:+.4f}, {hi:+.4f}]",z["verdict"]])
                best_step = min(d["arms"][b]["matched_ot"] for b in ARMS)
                for a in ARMS:
                    v = d["arms"][a]
                    matched_marks.append({2} if v["matched_ot"]==best_step else set())
                    details.append([label,ARMS[a],f"{v['matched_ot']:.4f}",f"{v['steps']:.1f}",
                        f"{v['cost']['P']['copies']:,.0f}",f"{v['cost']['Q']['copies']:,.0f}"])
            style.table(c,174,["条件","初始","只移动","只调比例","联合","真源间"],rows,
                        [117,75,77,82,73,WIDTH-424],bolds=marks,size=10,row_h=21)
            style.heading(c,320,"各条件下，联合更新相对两种对照的改善")
            style.table(c,335,["条件","对照","差值","校正区间","判断"],contrasts,
                        [115,79,84,142,WIDTH-420],size=9.6,row_h=18)
            style.heading(c,535,"相同 12 步与最终预算下的成本")
            style.table(c,550,["条件","方法","12 步误差","末档步数","目标副本","模型副本"],details,
                        [103,76,84,75,86,WIDTH-424],bolds=matched_marks,size=9,row_h=17)
            c.showPage()
        page(c,5,"量子测量与三种更新方式")
        c.saveState()
        c.translate(M,H-436)
        circuit(c)
        c.restoreState()
        style.heading(c,469,"正式对照的参数与评分")
        cfg = style.read(OUT.parents[1]/"research/protocols/NATIVE-007.json")
        grid = []
        for key,name in TASKS.items():
            t = cfg["tasks"][key]
            grid.append([name,t["tickets"],t["axes"],*[f"{n:,}" for n in t["budgets"]]])
        style.table(c,482,["任务","分支","每步复切向轴","前档 P+Q","末档 P+Q"],grid,
                    [136,62,106,97,WIDTH-401],size=10,row_h=21)
        style.paragraph(c,584,"核接受率为 exp[2(F-1)]，F 为保真度。每个轴取实、虚两方向，每侧每方向两次首提案。位置步长为 0.16/(1+已用副本/末档预算)，概率步长为 0.35/(1+步数/12)^0.65。",10.2,15)
        style.paragraph(c,644,"每个实例每种源的三种方法共享 500 个训练事件及 120 个新评分态，另用 120 个独立目标态作真源间参照。初值为随机纯态或从公开结构偏转 0.20 弧度，分支初始等权。学习端使用筛选与切向读数。留出态矢仅用于评分，按 1-F 代价做加权最优输运。",10.2,15)
        style.paragraph(c,722,"P、Q 分别指目标和模型副本。取末档上限内最后一个完整更新；跨额批次记入执行账。原始论文、训练源与数据划分见 research/cards/NATIVE-007.md。",10,15)
        c.showPage()
        diag = style.read(OUT/"mass-diagnostics.json")
        if not diag["signature"].startswith(sig):
            raise ValueError("Wrong diagnostic replay signature")
        diagnostics(c,report,diag)
        closeout(c,style.read(previous.FOLDER/"comparison.json"))
        c.save()
        fig = Canvas(str(tmp/(figure+".pdf")),pagesize=(WIDTH,FIG_H),invariant=1)
        fig.setTitle("分支位置与生成概率的量子测量线路")
        circuit(fig)
        fig.showPage()
        fig.save()
        subprocess.run([poppler,"-singlefile","-r","180","-png",str(tmp/(figure+".pdf")),
                        str(tmp/figure)],check=True)
        # Check that every report page renders and that the registered verdict survived export.
        subprocess.run([poppler,"-r","72","-png",str(tmp/report_name),str(tmp/"check")],check=True)
        from pypdf import PdfReader
        with (tmp/report_name).open("rb") as stream:
            pdf = PdfReader(stream)
            if (len(pdf.pages)!=7 or len(list(tmp.glob("check-*.png")))!=7 or
                    report["decision"] not in pdf.pages[0].extract_text()):
                raise ValueError("PDF validation failed")
        for name in (report_name,figure+".pdf",figure+".png"):
            if not (dest/name).is_file() or (tmp/name).read_bytes() != (dest/name).read_bytes():
                (tmp/name).replace(dest/name)


if __name__=="__main__":
    directory = Path(sys.argv[1])
    def load(name):
        return json.loads((directory/name).read_text(encoding="utf-8"))
    render(load("comparison.json"),load("plan.json"),OUT,directory.name,sys.argv[2])
