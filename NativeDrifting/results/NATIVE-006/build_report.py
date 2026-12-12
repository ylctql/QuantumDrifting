"""Build the tables and vector circuit from the verified NATIVE-006 confirmation."""
import importlib.util
import os
from pathlib import Path
import subprocess
import tempfile

from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
RUN = "cdf54e6a3a84c9d7"
FOLDER = ROOT / "runs/NATIVE-006" / RUN
# Reuse the archive's embedded fonts, column-width checks and table style.
spec = importlib.util.spec_from_file_location("report_style", OUT.parent/"NATIVE-005/build_report.py")
style = importlib.util.module_from_spec(spec)
spec.loader.exec_module(style)
W, H, M, WIDTH = style.W, style.H, style.M, style.WIDTH
text, rule, rect, paragraph = style.text, style.rule, style.rect, style.paragraph
heading, table, best = style.heading, style.table, style.best
TASKS = {"aligned": "正交双态", "tilted": "双重错配", "noise": "XX/ZZ 噪声", "balanced": "均衡双态"}
ARMS = {"move": "只移动", "mass": "只调比例", "joint": "两者都调"}
PRIMARY = {"aligned": "mass_error", "tilted": "ot", "noise": "ot", "balanced": "mass_error"}
DECISIONS = {"supported": "通过", "unsupported": "未通过", "unresolved": "未决"}


def page(c, number, title, subtitle):
    text(c, M, H-36, "NativeDrifting   /   实验结果", 10, True, style.TEAL)
    text(c, W-M-116, H-36, "NATIVE-006  /  正式确认", 10, color=style.MUTED)
    rule(c, M, H-47, W-M, H-47)
    text(c, M, H-86, title, 24, True)
    paragraph(c, 104, subtitle, 11.4, 18)
    rule(c, M, 38, W-M, 38)
    text(c, M, 22, "有限副本模拟   /   量子态位置与生成比例", 9, color=style.MUTED)
    text(c, W-M-23, 22, f"{number} / 4", 9, color=style.MUTED)


def metric_rows(data, selections):
    rows, marks = [], []
    for task, key, name in selections:
        d = data["tasks"][task]
        vals = [d["arms"][a]["budgets"][-1]["scores"][key] for a in ARMS]
        scale = 100 if key in ("mass_error", "p_xx_error") else 1
        def fmt(v):
            return f"{scale*v:.2f}" if scale == 100 else f"{v:.4f}"
        rows.append([TASKS[task], name, d["pairs"], fmt(d["initial"][key]), *map(fmt, vals)])
        marks.append(best(vals, 4))
    return rows, marks


def scores_table(c, top, data, selections):
    rows, marks = metric_rows(data, selections)
    return table(c, top, ["任务", "平均误差", "配对", "初始", *ARMS.values()], rows,
                 [83, 89, 50, 65, 69, 76, WIDTH-432], bolds=marks, row_h=25, size=10)


def quality(c, data):
    total = sum(d["pairs"] for d in data["tasks"].values())
    page(c, 1, "调整比例能纠正偏差，收益随任务而变",
         f"正式实验共 {total:,} 个独立配对、{3*total:,} 次训练。每个配对的三种方法使用相同训练样本、初始线路和评分样本。下表列出最终预算下的平均误差。")
    heading(c, 179, "四项任务的主要结果")
    selections = [(task, PRIMARY[task], "比例（百分点）" if PRIMARY[task] == "mass_error" else "分布匹配")
                  for task in TASKS]
    scores_table(c, 194, data, selections)
    paragraph(c, 333, "数值越小越好。比例误差表示生成某种态的概率与目标相差多少个百分点。分布匹配误差以 1 减去保真度为代价，将生成态与目标态做最优匹配。粗体为三种训练方法中均值最低者。")
    heading(c, 402, "五项事先约定的比较")
    rows = []
    for x in data["contrasts"]:
        scale = 100 if x["metric"] == "mass_error" else 1
        digits = 2 if scale == 100 else 4
        def signed(v):
            return f"{scale*v:+.{digits}f}"
        low, high = x["interval"]
        rows.append([TASKS[x["task"]], ARMS[x["baseline"]], signed(x["mean"]),
                     f"[{signed(low)}, {signed(high)}]", signed(x["margin"]), DECISIONS[x["decision"]]])
    table(c, 417, ["任务","联合与谁比","误差减少","同时置信区间","门槛","判定"], rows,
          [86, 85, 76, 139, 68, WIDTH-454], row_h=25, size=10)
    paragraph(c, 581, "正数表示联合更新的误差更低；双态比例按百分点计，分布匹配按原分值计。五项双侧配对 t 区间经 Bonferroni 校正，整组置信水平为 95%。区间下限超过门槛才通过。均衡任务容许额外误差低于 3 个百分点，区间跨过这条线。")
    heading(c, 671, "哪种方法在什么时候有用")
    paragraph(c, 685, "两个态的位置已经准确时，冻结位置、只学比例得到更小的误差。位置和比例起初都有偏差时，联合更新胜过只移动，只调比例的平均匹配误差仍最低。公开噪声任务需要移动量子态；在这项设置下，额外调比例带来的改善小于预设的 0.01 门槛。")
    c.showPage()


def diagnostics(c, data):
    page(c, 2, "模式的位置和出现次数，可以分别检查",
         "一个方法可能把总体分布拟合得更好，同时把某个模式移得更远。下面把概率、位置和物理读数分别展开。")
    heading(c, 167, "最终预算下的分项误差")
    scores_table(c, 181, data, [("aligned","support_error","最差位置"),
                  ("tilted","mass_error","比例（百分点）"), ("tilted","support_error","最差位置"),
                  ("noise","p_xx_error","XX（百分点）"), ("balanced","support_error","最差位置")])
    paragraph(c, 342, "最差位置误差取两个目标态中离最近生成分支更远者的失真度。XX 概率从 |10〉平均布居换算，目标为 80%。诊断使用模拟器态矢；训练仅使用筛选比特和测量结果。")
    heading(c, 409, "在同一检查点同时达到两个目标")
    rows, marks = [], []
    for key, label in TASKS.items():
        d = data["tasks"][key]
        hits = [d["arms"][a]["first_threshold"]["both"]["hits"] for a in ARMS]
        rows.append([label, *[f"{v}/{d['pairs']}" for v in hits]])
        marks.append(best(hits, 1, maximize=True))
    table(c, 424, ["任务", *ARMS.values()], rows, [140, 125, 125, WIDTH-390],
          bolds=marks, row_h=25, size=10.5)
    paragraph(c, 562, "分母含全部正式重复。双态要求比例误差 ≤5 个百分点、最差位置失真 ≤0.02；噪声要求 XX 概率误差 ≤10 个百分点、分布匹配误差 ≤0.20。计数包含初始和三个预算检查点，只表明曾经达标。均衡任务全部在训练前就已达标。")
    heading(c, 647, "知道正确的测量基时，直接计数成本更低")
    direct = data["tasks"]["aligned"]["basis_count"]
    balanced = data["tasks"]["balanced"]["basis_count"]
    paragraph(c, 663, f"对每个训练事件测一次，只用 {direct['P_copies']} 份目标态副本。正交错配的平均比例误差为 {100*direct['scores']['mass_error']:.2f} 个百分点，均衡任务为 {100*balanced['scores']['mass_error']:.2f} 个百分点。这项对照利用已知正交基，只适用于相应的两个任务。")
    c.showPage()


def resources(c, data):
    page(c, 3, "同一副本预算下，三种方法把成本花在哪里",
         "双态任务每次最多 16,384 份目标和模型副本，双比特噪声最多 384,000 份。表中为每次训练在末档预算内的均值，四舍五入到整份。")
    heading(c, 165, "最终快照的实际消耗")
    rows = []
    for task, label in TASKS.items():
        for arm, name in ARMS.items():
            bills = data["tasks"][task]["arms"][arm]["budgets"][-1]["mean_side_cost"]
            p, q = bills["P"], bills["Q"]
            values = [p["copies"], q["copies"], p["rejected"]+q["rejected"],
                      p["screen_inverses"]+q["screen_inverses"], p["anchors"]+q["anchors"]]
            rows.append([label, name, *[f"{v:,.0f}" for v in values]])
    table(c, 180, ["任务","方法","目标副本","模型副本","拒绝候选","筛选逆线路","切向读出"], rows,
          [79, 64, 72, 72, 74, 85, WIDTH-446], row_h=20, size=9.8)
    paragraph(c, 455, "只调比例用每轮首次筛选的成败即可更新。含位置更新的方法在筛选失败后重试，并为每次切向读出再制备一份接受态。联合更新把同一批首次筛选结果用于调比例，两侧副本各计一次。原始收据另记跨过最终预算的模拟批。")
    heading(c, 545, "多少副本能把概率学准")
    aligned = data["tasks"]["aligned"]["arms"]
    for j, a in enumerate(("mass","joint")):
        hit = aligned[a]["first_threshold"]["mass_error"]
        paragraph(c, 561+28*j, f"正交双态 · {ARMS[a]}：{hit['hits']}/{hit['total']} 次曾把比例误差降到 5 个百分点内，首次观测达标的中位成本为 {hit['median_first_observed_copies']:,} 份。", 10.5, 15)
    noise = data["tasks"]["noise"]["arms"]["joint"]["first_threshold"]
    paragraph(c, 637, f"XX/ZZ 噪声 · 两者都调：XX 概率达标的中位成本为 {noise['p_xx_error']['median_first_observed_copies']:,} 份，整体分布匹配达标为 {noise['ot']['median_first_observed_copies']:,} 份。同时达标的次数少于一半，因此没有可报告的同时达标中位数。")
    paragraph(c, 703, "成本仅在预设检查点读取。计算中位数时，预算内尚未达标的运行排在所有已达标运行之后。硬件执行耗时和门噪声不在本实验的计费范围内。")
    c.showPage()


def circuit(c):
    rect(c, 0, 0, WIDTH, 268, "#F6FAF9", style.LINE, 6)
    text(c, 16, 245, "联合更新的测量线路", 14, True, style.TEAL)
    text(c, 16, 223, "对每个查询分支 i，两侧各自抽候选 Y：目标按训练池抽，模型按当前比例 q 抽。", 10.4)
    def gate(x, y, label, width):
        rect(c, x, y-12, width, 24, style.PAPER, style.TEAL, 3)
        text(c, x+width/2, y-4, label, 10, True, style.TEAL, center=True)
    def wire(y, body):
        rule(c, 109, y, 313, y, style.INK, 1)
        for x, name, width in body:
            gate(x, y, name, width)
    text(c, 16, 187, "筛选  |Y〉各副本", 10, True)
    wire(190, [(123,"查询逆线路",75), (222,"测量计算基",78)])
    text(c, 323, 187, "全为零则通过，记首次结果。", 10)
    text(c, 16, 157, "每个候选需 Poisson(2) 份副本；零份直接通过。需读出位置时，失败即在同侧重抽。", 10, color=style.MUTED)
    text(c, 16, 127, "读出  |Y〉新副本", 10, True)
    wire(130, [(117,"查询逆线路",60), (182,"切向基旋转",63), (251,"测量",49)])
    text(c, 323, 127, "切向结果取 +1、-1 或 0。", 10)
    rule(c, 15, 104, WIDTH-15, 104)
    text(c, 16, 84, "位置更新", 10.5, True, style.TEAL)
    text(c, 82, 84, "两侧切向均值之差给出旋转方向，用酉旋转移动各分支。", 10.4)
    text(c, 16, 61, "比例更新", 10.5, True, style.TEAL)
    text(c, 82, 61, "两侧首次通过率之差为 w；把各 q 乘以 exp(ηw) 后归一化。", 10.4)
    rule(c, 15, 45, WIDTH-15, 45)
    text(c, 16, 23, "推理", 10.5, True, style.TEAL)
    text(c, 82, 23, "按更新后的 q 抽一个标签，在初始寄存器上运行对应制备线路一次。", 10.4)


def methods(c, protocol):
    page(c, 4, "两种更新共享哪些测量记录",
         "只移动保留均匀比例；只调比例冻结制备线路；两者都调用同一时刻的线路和概率计算两种更新，再一起写回。")
    c.saveState()
    c.translate(M, H-422)
    circuit(c)
    c.restoreState()
    heading(c, 463, "如何训练与评分")
    paragraph(c, 479, f"每个配对重抽 {protocol['train_events']} 个可重放的训练事件。正交双态的目标比例在 80:20 与 20:80 间交换。双重错配的两个目标态保真度为 0.25，初始位置同向偏转 0.28 弧度。噪声任务有 12 个模型分支，XX 概率为 0.8，旋转角在 ±π/3 间均匀取样。")
    paragraph(c, 552, "模型对每个切向方向、每侧取两个独立首次候选。位置步长从 0.16 开始，除以 (1 + 已用副本数 / 最大预算)。比例步长从 0.35 开始，除以 (1 + 步数 / 12) 的 0.65 次幂。")
    paragraph(c, 624, "双态的匹配误差按已知目标分布精确计算。噪声任务用六组独立留出目标，每组 96 个，比较生成态与留出态的最佳匹配。评分所用态矢与真实概率只在模拟和评估侧可见。")
    heading(c, 702, "数据与重建")
    paragraph(c, 718, f"工作卡 NATIVE-006 · 正式确认签名 {RUN}。先运行 research/branch_mass_study.py verify 核验收据，再用本归档的 build_report.py 从 comparison.json 构建报告和线路图。64 个开发配对仅用于定数和估时。", 10, 15)
    c.showPage()


def main():
    for alias, name in (("Deng","Deng.ttf"), ("DengBold","Dengb.ttf")):
        pdfmetrics.registerFont(TTFont(alias, str(Path(os.environ["WINDIR"])/"Fonts"/name)))
    report = style.read(FOLDER/"comparison.json")
    plan = style.read(FOLDER/"plan.json")
    protocol = style.read(ROOT/"research/protocols/NATIVE-006.json")
    if {k:v["pairs"] for k,v in report["tasks"].items()} != {k:v["pairs"] for k,v in plan["tasks"].items()}:
        raise ValueError("Confirmation and planned counts differ")
    with tempfile.TemporaryDirectory(dir=OUT) as temporary:
        temp = Path(temporary)
        fig = Canvas(str(temp/"branch-readout.pdf"), pagesize=(WIDTH,268))
        fig.setTitle("两种更新共享的测量线路")
        circuit(fig)
        fig.showPage()
        fig.save()
        subprocess.run(["pdftoppm","-singlefile","-r","200","-png",str(temp/"branch-readout.pdf"),
                        str(temp/"branch-readout")], check=True)
        c = Canvas(str(temp/"branch-mass-results.pdf"), pagesize=A4)
        c.setTitle("量子态位置与生成比例：四项确认实验")
        quality(c, report)
        diagnostics(c, report)
        resources(c, report)
        methods(c, protocol)
        c.save()
        for name in ("branch-mass-results.pdf","branch-readout.pdf","branch-readout.png"):
            (temp/name).replace(OUT/name)
    print(OUT/"branch-mass-results.pdf")


if __name__ == "__main__":
    main()
