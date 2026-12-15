"""Rebuild NATIVE-029's analytic brief and Bell diagram from its signed algebra check."""
import math
from pathlib import Path
import subprocess
import sys
from hashlib import sha256

from pypdf import PdfReader
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / "research"))
from curve_progress import Progress
from run import canonical, digest, read

RUN = ROOT / "runs/NATIVE-029/7cb00367675c9b90"
INK, DARK, GRAY = "#132F48", "#273F54", "#51687A"
TEAL, ORANGE, FAINT, RULE = "#006F69", "#AB4D24", "#ECF6F4", "#D1DFE4"
W, H = 600, 820
LEFT, RIGHT = 44, W-44
for face, name in [("cn", "msyh.ttc"), ("bold", "msyhbd.ttc")]:
    pdfmetrics.registerFont(TTFont(face, "C:/Windows/Fonts/" + name))


def verify():
    manifest = read(RUN / "manifest.json")
    sig = digest(canonical(manifest))
    summary = read(RUN / "summary.json")
    rec = read(RUN / "cell-identities.json")
    assert summary["passed"] and rec["body"]["passed"] and sig.startswith(RUN.name)
    assert sig == summary["signature"] == rec["body"]["signature"]
    assert digest(canonical(rec["body"])) == rec["sha256"]
    for path, value in manifest["files"].items():
        assert sha256((ROOT / path).read_bytes()).hexdigest() == value, path
    obs = rec["body"]["observation"]
    assert obs["metrics"]["widths_checked"] == 4
    assert abs(obs["rho"] - (1 - (1-math.sin(.6)/.6)/2*math.cos((.30+.62*math.sqrt(2))/2)**2)) < 1e-14
    cone = read(OUT / "cone_check.json")
    assert cone["parent"] == sig
    assert cone["supplement_sha256"] == digest((OUT / "cone_check.py").read_bytes())
    obs["cone"] = cone["results"]
    return obs


def text(x, y, s, size=11, color=DARK, font="cn", center=False):
    width = pdfmetrics.stringWidth(s, font, size)
    x = x-width/2 if center else x
    assert x >= 0 and x+width < W-18, s
    c.setFillColor(HexColor(color))
    c.setFont(font, size)
    c.drawString(x, H-y, s)


def line(x, y, x2, y2, color=RULE, width=.75):
    c.setLineWidth(width)
    c.setStrokeColor(HexColor(color))
    c.line(x, H-y, x2, H-y2)


def box(x, y, w, h, color):
    c.setFillColor(HexColor(color))
    c.rect(x, H-y-h, w, h, fill=1, stroke=0)


def page(no, topic, title, lead):
    text(LEFT, 36, "NATIVE DRIFTING     /     029", 9, TEAL, "bold")
    text(392, 36, topic, 9, GRAY)
    line(LEFT, 48, RIGHT, 48)
    text(LEFT, 90, title, 23, INK, "bold")
    text(LEFT, 119, lead, 11.4, TEAL, "bold")
    line(LEFT, 768, RIGHT, 768)
    text(LEFT, 790, "量子原生漂移研究     /     2026.12.13      ·      理论分析与代数核验", 8.7, GRAY)
    text(518, 790, f"0{no} / 05", 9, TEAL, "bold")


def head(y, s):
    text(LEFT, y, s, 14.3, INK, "bold")


def body(y, *lines):
    for j, s in enumerate(lines):
        assert pdfmetrics.stringWidth(s, "cn", 11) <= RIGHT-LEFT+1, s
        text(LEFT, y+j*19, s)


def formula(y, s):
    box(LEFT, y, RIGHT-LEFT, 41, FAINT)
    text(W/2, y+26, s, 13.3, TEAL, "bold", True)


def overview():
    page(1, "理论摘要      /      可训练性", "QDM 何时失去教师信号？",
         "两层 Ising 教师提供全局读出的下界。另一个关联过程族给出两种读出的严格分离。")
    head(164, "两层 Ising 过程的限制来自可见信息")
    body(191, "教师参数抽一次，随后按三维潜变量生成可重放的随机过程。如果学习器只能得到",
         "“所有 Bell 对都成功”这一位，即使自适应选择查询，想以固定正概率将总体相对",
         "分布误差 R 降到任一固定的 r < 1，也需要随比特数指数增长的教师调用。")
    formula(251, f"至少一个教师位成功的概率  ≤  M × ρ^n       ρ ≈ {obs['rho']:.6f}")
    body(319, "M 计入所有教师位，包括拒绝和筛选。此界允许免费精确计算学生一侧。它约束的",
         "是从陌生教师获得的信息。单靠增加每次移位的读数，无法放大期望教师项。")
    head(388, "同一任务上，保留哪一位会改变学习成本")
    body(415, "设 n = 4m，两个等权分支有 m 个未知后区角度。各区单独看无法区分所有角度",
         "同时反号的两位教师。下表均要求学到完整过程分布，教师标签不可见。")
    box(LEFT, 455, 512, 30, INK)
    for x, label in [(54, "允许的教师读出"), (252, "学习规则"), (405, "固定精度下的成本")]:
        text(x, 475, label, 10.3, "#FFFFFF", "bold")
    for k, row in enumerate([
        ("全部 Bell 对的联合成功位", "任意自适应算法", "指数下界"),
        ("筛选随机一对，移位读指定对", "同步投影漂移", "多项式上界")]):
        for x, s in zip([54, 252, 405], row):
            text(x, 509+36*k, s, 10.4, [ORANGE, TEAL][k] if x == 405 else DARK,
                 "bold" if x == 405 else "cn")
        line(LEFT, 521+36*k, RIGHT, 521+36*k)
    head(602, "结论止于哪里")
    body(631, "这里没有推导 Adam 的净更新必然趋于零，也没有给出旧实验有限面板 T 的首次",
         "达标成本。两层 Ising 上的局部漂移是否收敛仍待验证。")
    box(LEFT, 687, 512, 59, "#F2F5F7")
    text(56, 709, "证据等级    解析推导与 1 至 4 比特代数自检，无新增训练、评分或硬件读数。", 10.2, INK)
    text(56, 730, "逐步证明、有限面板条件与反例见同卡正文《QDM 的全局读出何时失去教师信号》。", 9.7, GRAY)


def proof():
    page(2, "全局访问      /      证明要点", "从隐藏偏置到学习下界",
         "固定教师的其他参数后，各站点的 Z 偏置仍然独立。两层使用同一个偏置。")
    head(160, "01    把纠缠门移到固定的两端")
    body(187, "记 E 为相邻 ZZ 耦合，Z 和 R 分别为单点 Z 与 X 旋转的张量积。E 与 Z 对易，",
         "重复两层的过程可写成 Y = E (Z R Z) E R。固定潜输入、符号、X 和 ZZ 偏置后，",
         "两端只是 Choi 空间里的幺正换基。中间的平均投影精确分解为单点张量积。")
    body(258, "令 b 在 [−0.30, 0.30] 均匀，x 是固定的 X 旋转角。单点向量的奇分量独占特征值",
         "cos²(x/2) × E[sin² b]。其余谱的总和至多为 ρ。故任意独立查询的平均全局",
         "重叠 F 以及正负两次移位的平均重叠都不超过 ρ^n。")
    head(342, "02    核值接近常数，移位差变小")
    body(368, "令 w 为原泊松筛选的通过概率，泊松均值为 2，至多筛选 120 次。零次筛选自动",
         "通过，故 w 至少为 exp(−2)。对每个教师先求接受后的平均移位差 h，再取先验平均。")
    formula(405, "h = E[w(F) (F(+) − F(−))] / E[w(F)]        E |h| ≤ 2 exp(2) ρ^n")
    body(472, f"这个保守上界在 8 比特仍有 ρ^8 ≈ {obs['rho']**8:.4f}。它无法预测旧快照的零梯度比例。")
    head(517, "03    允许重放和调整查询后，界仍然成立")
    body(545, "预先生成一条所有教师读数都失败的路径。它可以照常更新学生、调整预算和重放",
         "事件。首次成功前，真实路径与它相同。沿对照路径，每个查询都独立于隐藏偏置。",
         "对最多 M 个位置取并集，分叉概率至多为 M ρ^n。")
    body(615, "用 s(F) = 1 − √(1 − F) 计算教师内部、学生内部和跨组相似度 A、B、C。三维潜",
         "输入相近的概率给 A 一个 n 的 −3/2 次方量级的下界。对照路径的平均 C 至多为",
         "ρ^n。要让 R = 1 − 2C/(A + B) 降到 r，必须有 C ≥ (1 − r) A / 2。")
    line(LEFT, 682, RIGHT, 682)
    text(LEFT, 706, "核验记录    " + RUN.name + "    /    幂次来自潜变量维度，ρ 来自偏置先验。", 9.9, GRAY)
    m = obs["metrics"]
    text(LEFT, 729, f"最大恒等式误差 {m['max_identity_error']:.3e}       最大差分误差 {m['max_derivative_error']:.3e}       超界量 0", 10, TEAL, "bold")


def positive():
    page(3, "局部读出      /      收敛与边界", "单点读数怎样保留跨区关联",
         "同一事件可以重放。先用随机站点筛选，再在同一事件上读后区的指定站点。")
    head(162, "标签同时决定两个区的旋转方向")
    body(190, "前区 3m 个站点各转 σπ/2，后区 m 个站点分别转 σt[j]，均为 Z 旋转。标签 σ 等",
         "概率取正负号。未知角度各在 [−π/12, π/12]。学生以 u 代替 t，独立抽取标签。",
         "两区各取一站点输入 |+〉，测量 Y 与 Y 的联合期望为 sin(t[j])，能识别相对符号。")
    body(262, "独立均匀的未知角度给每个后区站点的平均 Choi 投影一个小于 1 的最大特征值。",
         "全局一位读出的学习下界沿用第 2 页的证明。局部筛选时，同号和异号的单对成功",
         "率分别至少为 3/4 和至多为 1/4。接受后，教师标签与查询同号的概率 p 至少为 2/3。")
    head(352, "同一个筛选概率会影响所有角度")
    formula(372, "H[j](u,t) = p sin(t[j] − u[j]) − (1 − p) sin(t[j] + u[j])")
    body(441, "以 H(u,t) 减去 H(u,u) 得净方向 g。把同号概率固定后，各坐标朝真值移动的系数",
         "在 0.244 至 1 之间。再还原学生的筛选概率，额外误差至多为最大角差的 1/16。",
         "把 u + g 投影回允许区间，最大角差缩至原来的 5/6 以下。")
    body(513, "从零出发，按轮增加配对事件数，把估计误差控制在当轮误差上限的 1/12 以内。",
         "最大角差上限每轮乘 11/12，降到 2ε/√m 时，全局分布误差 R 至多为 ε。固定",
         "置信度和精度下，所需配对数为 O(m² log m)，每组每侧期望正向调用少于 23 次。")
    head(604, "局部读出仍有盲区")
    body(632, "在均匀偶校验和奇校验两种 Z 串分布上，同一事件少于 n 次的单对成败记录完全",
         "同分布。若每个句柄最多重放 128 次，n > 128 时再多句柄也无济于事。完整位串",
         "却可以直接读出奇偶。这也说明理想指数核能辨识分布，不保证有限预算够用。")
    line(LEFT, 705, RIGHT, 705)
    text(LEFT, 731, "适用条件    此处每个事件是乘积过程。迁移到纠缠线路前需要重新分析单门影响范围。", 10, GRAY)


def cone_page():
    page(4, "两层 Ising      /      局部估计", "移位时只需关注至多四个 Bell 对",
         "筛选仍在所有站点均匀抽取。移位时可以缩小抽取范围，同时保持局部核的期望不变。")
    head(161, "先确定单门能影响哪些读数")
    body(189, "单对成功率由相应站点的 X、Y、Z 三个算子经过查询线路后的结果决定。单点旋转",
         "不扩大算子支撑。每层对角门彼此对易，整层最多向两侧各扩一格。待移位的对角门",
         "可放在该组最前面，所以只需考虑之前的完整层。")
    box(LEFT, 253, 512, 143, "#F2F6F8")
    text(58, 276, "示意    分别移位第一层、第二层中连接第 4 和第 5 个站点的 ZZ 门", 10, INK, "bold")
    for idx, (label, keep) in enumerate([("第一层", [4, 5]), ("第二层", [3, 4, 5, 6])]):
        y = 308 + 34*idx
        text(58, y+4, label, 10.5, INK)
        line(148, y, 498, y, "#91A7B1", 1.2)
        for i in range(1, 9):
            x = 98 + i*50
            c.setFillColor(HexColor(TEAL if i in keep else "#DCE6E9"))
            c.circle(x, H-y, 11, fill=1, stroke=0)
            text(x, y+3.5, str(i), 9.5, "#FFFFFF" if i in keep else GRAY, "bold", True)
    text(58, 380, "绿色为候选集合 S。第一层只取本门站点，第二层加入左右最近邻，边界处截断。", 10, GRAY)
    head(433, "把估计误差控制在单门信号的自然尺度")
    body(459, "均匀抽取 S 内一对，测正负移位成功比例的差，再乘 |S| / n。集合外各对的期望差",
         "都为零，返回值的绝对值至多为 4/n。对单侧单查询，若容许误差为 γ/n，失败概率",
         "至多为 δ，则取整到不少于 32 log(2/δ) / γ² 个独立接受事件即可。")
    body(532, "这个充分预算与比特数无关。每次完整查询的门数仍随 n 增加。若两侧相减后的",
         "信号远小于 1/n，或它与降低全局误差的方向无关，训练依然可能失败。")
    rows = obs["cone"]
    ng = sum(r["gates"] for r in rows)
    skipped = sum(r["excluded_pairs"] for r in rows)
    error = max(r["estimator_error"] for r in rows)
    head(613, "补充自检    /    枚举 Bell 结果")
    body(640, f"在 1 至 4 比特的 {ng} 个门位置，逐个比较限域估计的期望和全站点平均值。",
         f"共排除 {skipped} 个门与读出位置组合，估计公式最大绝对偏差为 {error:.3e}。")
    line(LEFT, 693, RIGHT, 693)
    text(LEFT, 718, "下一项判断    增加站点后，放大 n 倍的局部净方向能否继续提高跨组相似度？", 10.4, TEAL, "bold")
    text(LEFT, 738, "这里核对了局部读出公式。是否收敛到整族 Ising 教师，仍需独立分析。", 10, GRAY)


def circuit():
    page(5, "寄存器线路      /      读出权限", "同一次 Bell 测量可以返回不同信息",
         "每条横线代表 n 个比特。H 与受控 X 按对应站点并行执行，每次读出使用全新制备。")
    box(LEFT, 153, 512, 186, "#F4F7F9")
    for x, label in [(143, "制备 Bell 对"), (293, "相对过程"), (431, "解码"), (507, "读出")]:
        text(x, 180, label, 10, GRAY, "bold", True)
    for y, name in [(222, "系统"), (290, "参考")]:
        text(56, y+4, name, 10.3, INK)
        line(95, y, 525, y, INK, 1.3)
        box(492, y-14, 30, 28, INK)
        text(507, y+4, "M", 11.7, "#FFFFFF", "bold", True)
    for x in [174, 404]:
        line(x, 222, x, 290, INK, 1.2)
        c.setFillColor(HexColor(INK))
        c.setStrokeColor(HexColor(INK))
        c.circle(x, H-222, 3.6, stroke=0, fill=1)
        c.circle(x, H-290, 9.5, stroke=1, fill=0)
        line(x, 280.5, x, 299.5, INK, 1.2)
    for x, label, w, col in [(125, "H", 34, INK), (242, "Y", 68, TEAL),
                             (338, "U†", 68, TEAL), (450, "H", 34, INK)]:
        box(x-w/2, 207, w, 30, col)
        text(x, 227, label, 12, "#FFFFFF", "bold", True)
    text(55, 324, "两寄存器从全零开始。Y 是一次源正向，U† 是查询逆。M 表示逐位计算基测量。", 10, GRAY)
    head(380, "读出规则决定学习器能看到什么")
    for i, (label, s1, s2) in enumerate([
        ("全局", "仅当 2n 个结果全为零才返回 1，否则返回 0。",
         "筛选和正负移位均只使用这个联合成功位。"),
        ("局部", "筛选时每份副本独立均匀选一对，两位全零算成功。",
         "双分支例在移位时只读后区指定对，需利用乘积结构。"),
        ("完整位串", "保留每一对的测量结果，可以构造关联或奇偶统计。",
         "这比单对成功位提供更多信息，定理 2 的下界不适用。")]):
        y = 414 + i*66
        text(LEFT, y, label, 11.2, [ORANGE, TEAL, GRAY][i], "bold")
        text(144, y, s1, 10.7)
        text(144, y+19, s2, 10.7)
        line(LEFT, y+33, RIGHT, y+33)
    head(627, "每个接受事件的资源账")
    body(654, "从教师或冻结学生抽取句柄，抽 N 服从均值 2 的泊松分布。若 N > 120 则丢弃。",
         "其余情况执行 N 次筛选，全成功才接受，未通过就换句柄。零次筛选自动通过。",
         "接受后重放同一事件，门角分别移位 ±π/2，各测 4 次。每个句柄最多调用 128 次。")
    text(LEFT, 735, "推理只需等概率选正负分支，执行已学习的旋转。无需教师、查询逆或筛选。", 10.5, TEAL, "bold")


def build():
    global c, obs
    obs = verify()
    with Progress("NATIVE-029 PDF", 9) as bar:
        for name, pages in [("results", [overview, proof, positive, cone_page, circuit]), ("circuit", [circuit])]:
            c = Canvas(str(OUT / (name+".pdf")), pagesize=(W, H), invariant=True)
            c.setTitle("QDM 的全局读出何时失去教师信号" if name == "results" else "QDM 的 Bell 读出线路")
            c.setAuthor("NativeDrifting")
            for fn in pages:
                fn()
                c.showPage()
                bar.advance()
            c.save()
        pages = [p.extract_text() for p in PdfReader(OUT / "results.pdf").pages]
        assert len(pages) == 5 and pages[-1] == PdfReader(OUT / "circuit.pdf").pages[0].extract_text()
        assert f"{obs['rho']:.6f}" in pages[0] and RUN.name in pages[1]
        for k in ("max_identity_error", "max_derivative_error"):
            assert f"{obs['metrics'][k]:.3e}" in pages[1]
        assert "11/12" in pages[2] and "128" in pages[4]
        assert f"{max(r['estimator_error'] for r in obs['cone']):.3e}" in pages[3]
        bar.advance()
        for pg, name in [(1, "overview"), (5, "circuit")]:
            subprocess.run(["pdftoppm", "-png", "-scale-to", "1720", "-f", str(pg), "-l", str(pg),
                            "-singlefile", "results.pdf", name], cwd=OUT, check=True)
            bar.advance()


if __name__ == "__main__":
    build()
