"""Vector and raster circuit for the global Bell readout in NATIVE-036."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, FancyBboxPatch, FancyArrowPatch
from itertools import permutations

plt.rcParams.update({"font.family": "Microsoft YaHei", "mathtext.fontset": "stix",
                     "svg.fonttype": "path", "pdf.fonttype": 42, "axes.unicode_minus": False})
out = Path(__file__).resolve().parent
fig = plt.figure(figsize=(14, 8.45), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1])
ax.set(xlim=(0, 1400), ylim=(845, 0), aspect="equal")
ax.axis("off")
ink, muted, pale, rule = "#152D45", "#425B70", "#F4F7FA", "#CFDCE4"
blue, blue_bg = "#2455A6", "#E8F0FF"
green, green_bg = "#006856", "#E0F5EF"
orange, orange_bg = "#A24A09", "#FFF1DC"


def label(x, y, text, size=13, color=ink, align="left", bold=False):
    ax.text(x, y, text, ha=align, va="center", size=size, weight="bold" if bold else "normal",
            color=color, zorder=8)


def line(x, y, u, v, col=ink, width=1.25, kind="-", z=2):
    ax.plot([x, u], [y, v], color=col, lw=width, ls=kind, zorder=z, solid_capstyle="round")


def arrow(x, y, u, v, col=muted, scale=13, width=1.35):
    ax.add_patch(FancyArrowPatch((x, y), (u, v), arrowstyle="-|>", color=col,
                 lw=width, mutation_scale=scale, shrinkA=0, shrinkB=0, zorder=6))


def box(x, y, w, h, bg="white", edge=rule, radius=6, width=1.25, z=3):
    ax.add_patch(FancyBboxPatch((x-w/2, y-h/2), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                                lw=width, facecolor=bg, edgecolor=edge, zorder=z))


def cx(x, y, v):
    line(x, y, x, v, width=1.55)
    ax.add_patch(Circle((x, y), 5.7, color=ink, zorder=5))
    ax.add_patch(Circle((x, v), 11.2, facecolor="white", edgecolor=ink, lw=1.55, zorder=4))
    line(x-11, v, x+11, v, width=1.45, z=5)
    line(x, v-11, x, v+11, width=1.45, z=5)


label(40, 43, "最优传输训练中的量子线路", 23, bold=True)
label(1360, 45, "三比特随机幺正系综   /   全局 Bell 读出", 13, muted, "right")
line(40, 84, 1360, 84, rule)
for x, s, col in [(237, 120, muted), (480, 120, blue), (719, 120, green),
                  (944, 120, muted), (1215, 120, muted)]:
    label(x, s, {237: "制备三对 Bell 态", 480: "教师正向", 719: "学生查询逆",
                 944: "逆 Bell 变换", 1215: "六位联合判定"}[x], 13, col, "center", True)
ys = [177, 225, 273, 345, 393, 441]
for i, y in enumerate(ys):
    wire = "q" if i < 3 else "r"
    label(50, y, rf"$ {wire}_{i%3}\ \ |0\rangle$", 15)
    line(116, y, 1044, y)
    if i < 3:
        for x in (151, 997):
            box(x, y, 35, 34, "white", ink, 3)
            label(x, y, "H", 13, ink, "center")
        cx(221+48*i, y, ys[i+3])
        cx(929-46*i, y, ys[i+3])
    x = 1061
    box(x, y, 43, 34, pale, muted, 4)
    ax.add_patch(Arc((x, y+7), 28, 23, theta1=180, theta2=360, color=ink, lw=1.3, zorder=5))
    arrow(x, y+7, x+8, y-10, ink, 8, 1.2)
    for d in (-1.65, 1.65):
        line(x+22, y+d, 1119, y+d, muted, .95)
for x, title, aux, col, bg in [(480, r"$U_j$", "同一事件可重放", blue, blue_bg),
                               (719, r"$V_i^{\dagger}$", "固定潜输入", green, green_bg)]:
    box(x, 225, 188, 136, bg, col, 8, 1.65)
    label(x, 208, title, 26, col, "center")
    label(x, 257, aux, 12, col, "center")
label(600, 369, "参考寄存器保持不变", 12, muted, "center")
box(1239, 309, 240, 306, pale, rule, 9, 1.05)
label(1239, 200, "输出一个经典位", 13, ink, "center", True)
label(1239, 250, r"$000000\ \longrightarrow\ 1$", 18, green, "center")
label(1239, 290, "其余结果记为 0", 12, muted, "center")
line(1146, 324, 1332, 324, rule, 1, z=5)
label(1239, 359, r"$\Pr(1)=F_{ij}$", 18, ink, "center")
label(1239, 411, r"$=\frac{1}{64}\,|\mathrm{Tr}(V_i^\dagger U_j)|^2$", 18, ink, "center")
line(40, 493, 1360, 493, rule)
label(40, 532, "经典配对与参数更新", 17, bold=True)
label(1360, 534, "普通 OT   /   每个表格元素读出 4 次", 12, muted, "right")
line(420, 575, 420, 801, rule, 1)
line(867, 575, 867, 801, rule, 1)
label(42, 590, "1   统计全零次数", 14, bold=True)
label(455, 590, "2   选择总命中数最高的配对", 14, bold=True)
label(900, 590, "3   固定配对，移位一个门角", 14, bold=True)
hits = [[4, 3, 0], [4, 1, 0], [0, 0, 3]]
best = max(permutations(range(3)), key=lambda p: sum(row[j] for row, j in zip(hits, p)))
assert best == (1, 0, 2)
for i in range(3):
    label(151+63*i, 635, rf"$U_{i+1}$", 14, blue, "center")
    label(89, 671+41*i, rf"$V_{i+1}$", 14, green, "center")
    for j in range(3):
        sel = j == best[i]
        x, y = 151+63*j, 671+41*i
        box(x, y, 58, 36, orange_bg if sel else pale, orange if sel else pale, 3, 1.15)
        label(x, y, str(hits[i][j]), 13, orange if sel else muted, "center", sel)
label(43, 800, "三对样本的示例，每行和每列各选一格。", 11.2, muted)
label(455, 649, r"$\sigma^\star=\arg\max_{\sigma}\sum_i\widehat{F}_{i,\sigma(i)}$", 19)
label(455, 708, r"$V_1\to U_2,\quad V_2\to U_1,\quad V_3\to U_3$", 16, orange)
label(455, 759, "示例中，最优配对共命中 10 次。", 12)
label(455, 800, "每个教师样本只能分给一个学生样本。", 11.2, muted)
label(900, 647, r"$g_i=\frac{1}{2}\,[\widehat{F}_{i,\sigma^\star(i)}^{\,+}-\widehat{F}_{i,\sigma^\star(i)}^{\,-}]$", 18)
label(900, 701, r"对同一对线路重测，学生门角分别移位 $\pm\pi/2$。", 12)
label(900, 754, "实际批量为 8，每步调用教师 320 次", 12.2, green, bold=True)
label(900, 799, r"$8^2\times4=256$ 次建表，$8\times2\times4=64$ 次移位。", 11.7, muted)
for ext in ("png", "svg", "pdf"):
    fig.savefig(out / ("ot-circuit." + ext), dpi=160)
plt.close(fig)
