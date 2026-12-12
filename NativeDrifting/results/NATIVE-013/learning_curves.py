"""Plot the independent holdout curves, with confidence intervals over teacher blocks."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np
from scipy.stats import t


OUT = Path(__file__).resolve().parent
RUN = OUT.parents[1] / "runs/NATIVE-013/49e89fb4a2342c8b"
# Physical dimensions also used when placing these vector figures in the A4 report.
WIDTH_PT = 595.2755905511812 - 80
METHODS = {
    "qdm": ("QDM 直接法", "#AC3928", "o", "-"),
    "dense-ot": ("稠密 OT", "#176199", "s", "-"),
    "debiased-ot": ("去偏小批 OT", "#9A6400", "^", "--"),
    "mmd": ("同核 MMD", "#715B97", "D", "-."),
    "physics": ("物理拟合", "#00796C", "v", "-"),
    "shadow": ("经典影子", "#4E6375", "P", "--"),
}
FAMILIES = {"offset":"公共偏移控制","correlated":"相关单峰","domains":"双峰无序"}
INK, MUTED, GRID = "#1A2D3A", "#4C6070", "#DFE6EA"


def primary_curves(summary):
    # The same teacher/seed combination is reused across K and replay conditions.
    # Average all its observations before estimating uncertainty across teacher IDs.
    cells = [k for k in summary["cells"] if "offset" not in k]
    budgets, nt, ns = summary["budgets"], summary["teachers"], summary["seeds"]
    blocks = np.zeros((nt,len(METHODS),len(budgets)))
    total = len(cells)*nt*ns
    done = 0
    tick = last = time.monotonic()
    tty = sys.stderr.isatty()
    def progress(state,final=False):
        elapsed = time.monotonic()-tick
        eta = f"  ETA {(total-done)*elapsed/done:.0f}s" if 0<done<total else ""
        line = f"figure data {state}  {done}/{total}  elapsed {elapsed:.1f}s{eta}"
        print(("\r"+line.ljust(82)) if tty else line,file=sys.stderr,
              end="\n" if final or not tty else "",flush=True)
    progress("reading")
    try:
        for cell in cells:
            local = np.zeros_like(blocks)
            for i in range(nt):
                for j in range(ns):
                    key = f"{cell}-t{i:03d}-s{j}"
                    body = json.loads((RUN/"confirmation"/(key+".json")).read_bytes())["body"]
                    if body["id"]!=key:
                        raise ValueError("Wrong receipt: "+key)
                    for m,method in enumerate(METHODS):
                        fit, = body["data"][method].values()
                        curve = fit["curve"]
                        if [p["budget"] for p in curve]!=budgets:
                            raise ValueError("Unexpected budget path: "+key)
                        local[i,m] += [p["error"][2][0] for p in curve]
                    done += 1
                    now = time.monotonic()
                    if now-last >= (.7 if tty else 30):
                        progress("reading")
                        last = now
            local /= ns
            expected = [np.asarray(summary["cells"][cell]["methods"][m]["audit_joint_curve"])[:,0]
                        for m in METHODS]
            np.testing.assert_allclose(local.mean(axis=0),expected,rtol=1e-11,atol=1e-14)
            blocks += local/len(cells)
    except BaseException:
        progress("interrupted/failed",True)
        raise
    progress("complete",True)
    avg = blocks.mean(axis=0)
    half = t.ppf(.975,nt-1)*blocks.std(axis=0,ddof=1)/np.sqrt(nt)
    return {m:np.column_stack((v,v-h,v+h)) for m,v,h in zip(METHODS,avg,half)}


def setup_axes(ax,budgets,threshold,detailed=False):
    ax.set_xscale("log",base=2)
    ax.set_xlim(budgets[0]/1.05,budgets[-1]*1.05)
    ticks = budgets[::2]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v:,.0f}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_ylim(-.0016,.065 if detailed else .046)
    ax.set_yticks([0,.02,.04,.06] if detailed else [0,.01,.02,.03,.04])
    ax.tick_params(labelsize=7 if detailed else 8,length=2,color="#92A3AD",pad=3)
    ax.grid(axis="y",color=GRID,linewidth=.6)
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["left","bottom"]].set_color("#9AA9B2")
    ax.axhline(threshold,color="#454D51",linestyle=(0,(2,3)),linewidth=.9,zorder=1)


def series(ax,budgets,curves,detailed=False):
    lines = {}
    for key,(label,color,marker,ls) in METHODS.items():
        avg,lo,hi = np.asarray(curves[key]).T
        ax.fill_between(budgets,lo,hi,color=color,alpha=.10,linewidth=0,zorder=1)
        line, = ax.plot(budgets,avg,color=color,marker=marker,linestyle=ls,
                        lw=(1.35 if detailed else 1.9) if key=="qdm" else (1.0 if detailed else 1.35),
                        markersize=2.8 if detailed else 4,markeredgewidth=.45,
                        markerfacecolor=color if key=="qdm" else "white",
                        zorder=4 if key=="qdm" else 3,label=label)
        lines[key]=line
    return lines


def overview(summary,curves):
    fig,ax = plt.subplots(figsize=(WIDTH_PT/72,4.75))
    fig.subplots_adjust(left=.122,right=.753,bottom=.17,top=.85)
    fig.text(.03,.968,"复杂无序任务的学习曲线",size=15,weight="bold",va="top")
    fig.text(.031,.897,"相关单峰与双峰无序，16 个条件等权平均",size=9,color=MUTED)
    budgets,eps = summary["budgets"],summary["threshold"]
    setup_axes(ax,budgets,eps)
    series(ax,budgets,curves)
    ax.set_xlabel("教师调用次数（每档翻倍）",fontsize=9)
    ax.set_ylabel("留出联合概率 RMSE",fontsize=9)
    ax.text(budgets[0]*1.06,eps+.0006,f"门槛 {eps}",fontsize=7.4,color="#42484D",
            bbox=dict(facecolor="white",edgecolor="none",pad=.8))
    label_y = -.004
    for key in sorted(METHODS,key=lambda m:curves[m][-1,0]):
        name,color,*_ = METHODS[key]
        y = curves[key][-1,0]
        label_y = max(y,label_y+.00305)
        ax.annotate(f"{name}  {y:.5f}",xy=(budgets[-1],y),xycoords="data",
                    xytext=(1.04,label_y),textcoords=ax.get_yaxis_transform(),
                    va="center",color=color,fontsize=7.8,weight="bold" if key=="qdm" else "normal",
                    arrowprops=dict(arrowstyle="-",lw=.65,color=color,shrinkA=1.5,shrinkB=2))
    fig.text(.031,.018,"点为实测预算，阴影为按教师分组的逐点 95% 置信区间。",fontsize=8,color=MUTED)
    return fig


def family_figure(summary,family):
    fig,axes = plt.subplots(4,2,figsize=(WIDTH_PT/72,8.05),sharex=True,sharey=True)
    fig.subplots_adjust(left=.117,right=.977,top=.865,bottom=.087,hspace=.40,wspace=.125)
    fig.text(.025,.974,FAMILIES[family]+"：八个条件的学习曲线",fontsize=14,weight="bold",va="top")
    budgets = summary["budgets"]
    for row,(k,replay) in enumerate(((4,"12"),(4,"free"),(8,"12"),(8,"free"))):
        for col,spins in enumerate((4,6)):
            ax=axes[row,col]
            cell=summary["cells"][f"n{spins}-{family}-k{k}-r{replay}"]["methods"]
            curves={m:cell[m]["audit_joint_curve"] for m in METHODS}
            setup_axes(ax,budgets,summary["threshold"],detailed=True)
            lines=series(ax,budgets,curves,detailed=True)
            replay_label="自由重放" if replay=="free" else "最多重放 12 次"
            ax.set_title(f"{spins} 自旋  /  {k} 分支  /  {replay_label}",loc="left",fontsize=8.5,pad=4)
    fig.legend(lines.values(),[line.get_label() for line in lines.values()],ncol=6,
               loc="upper center",bbox_to_anchor=(.5,.937),frameon=False,
               fontsize=7.7,columnspacing=1.1,handlelength=1.8,handletextpad=.4)
    fig.supylabel("留出联合概率 RMSE",x=.025,fontsize=9)
    fig.supxlabel("教师调用次数（每档翻倍）",y=.043,fontsize=9)
    fig.text(.025,.009,"灰色虚线为误差门槛 0.0125。阴影为该条件按教师分组的逐点 95% 置信区间。",color=MUTED,fontsize=7.7)
    return fig


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    args=parser.parse_args()
    for name in ("Deng.ttf","Dengb.ttf"):
        font_manager.fontManager.addfont(str(Path(os.environ["WINDIR"])/"Fonts"/name))
    plt.rcParams.update({"font.family":"DengXian","text.color":INK,"axes.labelcolor":INK,
                         "axes.titlecolor":INK,"xtick.color":MUTED,"ytick.color":MUTED,
                         "pdf.fonttype":42,"axes.unicode_minus":False})
    summary=json.loads((RUN/"comparison.json").read_bytes())
    curves=primary_curves(summary)
    with PdfPages(args.out/"learning-curves.pdf",metadata={"Title":"可重放无序多体态学习曲线"}) as pdf:
        fig=overview(summary,curves)
        pdf.savefig(fig)
        fig.savefig(args.out/"learning-curves.png",dpi=240)
        plt.close(fig)
        for family in FAMILIES:
            fig=family_figure(summary,family)
            pdf.savefig(fig)
            plt.close(fig)


if __name__=="__main__":
    main()
