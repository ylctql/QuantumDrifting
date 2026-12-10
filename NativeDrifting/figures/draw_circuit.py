"""Render the four-collision training circuit as a portable vector and raster figure."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({
    "font.family": "Microsoft YaHei", "mathtext.fontset": "stix",
    "svg.fonttype": "path", "axes.unicode_minus": False,
})
fig = plt.figure(figsize=(15.2, 8.05), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1])
ax.set(xlim=(0, 16), ylim=(0, 8.48), aspect="equal")
ax.axis("off")

ink = "#192D43"
muted = "#485D6D"
wire = "#273F54"
green, gp = "#146A68", "#E3F4EF"
plum, pp = "#79426A", "#F7ECF3"
line = "#D2DDE3"
grey = "#F6F8F9"

def txt(x, y, s, size=13, color=ink, ha="left", bold=False):
    ax.text(x,y,s,ha=ha,va="center",fontsize=size,color=color,
            fontweight="bold" if bold else "normal",zorder=6)

def rule(x1, y1, x2, y2, color=wire, width=1.4, style="-"):
    ax.plot([x1,x2],[y1,y2],color=color,linewidth=width,linestyle=style,
            solid_capstyle="round",zorder=2)

def arrow(x1,y1,x2,y2,color=wire,style="-"):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=11,
                 linewidth=1.25,color=color,linestyle=style,shrinkA=0,shrinkB=0,zorder=3))

def box(x,y,w,h,label="",size=14,edge=wire,face="white",radius=.065,lw=1.5):
    ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,
                 boxstyle=f"round,pad=0,rounding_size={radius}",edgecolor=edge,
                 facecolor=face,linewidth=lw,zorder=4))
    if label: txt(x,y,label,size,edge,"center")

def card(x,y,w,h):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=.12",
                 edgecolor=line,facecolor="#FCFDFD",linewidth=1,zorder=0))

txt(.48,7.98,"原生量子漂移模型的训练线路",25,bold=True)
txt(.50,7.48,"一次参数更新内冻结查询投影 X。上方量子线贯穿四次碰撞，每个下方端口使用独立的新鲜锚点寄存器。",14,muted)
for left,right,label,col in [(2.30,7.96,"目标系综 P  ·  吸引",green),
                             (8.63,14.36,"模型系综 Q  ·  排斥",plum)]:
    txt((left+right)/2,6.90,label,16,col,"center",True)
    rule(left,6.62,right,6.62,col,1.5)
    rule(left,6.62,left,6.53,col,1.5)
    rule(right,6.62,right,6.53,col,1.5)

ys,ya=5.70,4.62
txt(.53,6.14,"系统寄存器",12,muted)
txt(.49,ys,r"$|0^n\rangle$",17)
rule(.96,ys,1.28,ys)
box(1.61,ys,.69,.52,r"$U_z$",17)
arrow(1.96,ys,3.12,ys)
txt(2.53,6.00,r"$X$",16,ha="center")
pos=[3.72,6.86,10.08,13.22]
for i,(x,a,r,tag) in enumerate(zip(pos,("+t","-t","-t","+t"),("-","+","-","+"),("P","P","Q","Q"))):
    col,fill=(green,gp) if i<2 else (plum,pp)
    # Uninterrupted system wire, with a separate, local lower input to each two-register gate.
    if i+1<len(pos): rule(x+.58,ys,pos[i+1]-.58,ys)
    else: arrow(x+.58,ys,14.41,ys)
    rule(x-1.58,ya,x-.58,ya,col)
    box(x-1.10,ya,.60,.48,rf"$R_{{{r}}}$",15,col,"white")
    box(x,(ys+ya)/2,1.16,ys-ya+.48,rf"$S({a})$",17,col,fill,.075)
    for wy in (ys,ya):
        rule(x-.57,wy,x-.46,wy,col,1)
        rule(x+.47,wy,x+.57,wy,col,1)
    arrow(x+.59,ya,x+.91,ya,col)
    txt(x+.98,ya,r"$\mathrm{Tr}_A$",12,col)
    txt(x-1.14,4.14,rf"$\tau_{tag}(X)$",14,col,"center")
txt(14.51,ys,r"$\rho_{\rm teach}$",18)
txt(14.48,5.25,"保留系统",11,muted)
txt(.5,3.67,r"$S(a)=e^{-ia\,\mathrm{SWAP}}$",15)
txt(3.60,3.67,r"$R_\pm=e^{\pm i\pi X/2}$",15)
txt(6.80,3.67,r"$\mathrm{Tr}_A$ 表示丢弃本次锚点；每个 S 门作用于两个等宽寄存器。",12,muted)

card(.48,.42,7.36,2.82)
card(8.09,.42,7.43,2.82)
txt(.77,2.90,"用量子态副本制备锚点",16,bold=True)
txt(.78,2.46,"同一候选态 Y 可重复制备。抽取 N 份用于测试，另留一份。",12,muted)
txt(.78,1.86,r"$Y^{\otimes N}$",16)
arrow(1.54,1.86,1.92,1.86)
box(2.44,1.86,1.01,.48,r"各用 $U_z^\dagger$",12)
arrow(2.96,1.86,3.32,1.86)
box(4.04,1.86,1.40,.48,"测量全为零",12)
arrow(4.76,1.86,5.12,1.86,green)
txt(5.21,1.86,"接受预留的副本",12,green)
txt(.77,1.24,r"$N\sim\mathrm{Pois}(\lambda),\quad F=\mathrm{Tr}(XY),\quad \Pr(\mathrm{接受}\mid X,Y)=e^{\lambda(F-1)}$".replace(r"\mathrm{接受}",r"\mathrm{pass}"),15)
txt(.78,.79,"基准模拟直接用同一个核计算加权平均态。",11.8,muted)

txt(8.40,2.90,"生成器怎样学习这一步",16,bold=True)
txt(8.40,2.46,"固定教师态，同一个潜变量 z 再生成学生态。",12,muted)
txt(8.42,1.83,r"$\mathcal{L}=-\langle\psi_\theta(z)|\rho_{\rm teach}|\psi_\theta(z)\rangle$",16)
arrow(12.33,1.83,12.89,1.83,muted,style="--")
box(13.97,1.83,2.04,.51,"Adam 更新参数",12,edge=muted,face=grey)
rule(8.42,1.33,15.12,1.33,line,.85)
txt(8.42,.89,r"推理时，新 $z$ 经更新后的生成器一次制备，输出 $|\psi_{\theta'}(z)\rangle$。",12)
out=Path(__file__).resolve().parent
fig.savefig(out/"register-teacher-circuit.svg",format="svg",facecolor="white",
            metadata={"Title":"Quantum Drifting Model: four partial-SWAP collisions"})
fig.savefig(out/"register-teacher-circuit.png",dpi=180,facecolor="white")
plt.close(fig)

