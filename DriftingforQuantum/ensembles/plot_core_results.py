"""Render the archived resource curves and ensemble diagnostics without retraining."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUT = HERE.parent / "output"
FIGS = OUT / "figures" / "core_results"
PDF = OUT / "pdf" / "quantum_drift_core_results.pdf"
OLD = RESULTS / "conditional-full-c2ef7aa72f"
TAIL = RESULTS / "tail-full-34f16c6325"
BELL = RESULTS / "copy-stage1-dev-8856db2c322a"
MUB = RESULTS / "mub-escape-full-1ca34277da"
GRAPH = RESULTS / "graph-pairing-full-08ac650f2e"
CAP = {4: 4, 6: 6, 8: 11, 10: 27}
INK = "#182c38"
GRAY = "#50646d"
GRID = "#dae2e3"
STYLES = {
    "ar": ("原版漂移", "#007466", "o", "-"),
    "mmd": ("同核 MMD", "#bd542b", "s", "--"),
    "mmd_match": ("步长匹配 MMD", "#3d609c", "^", "-."),
    "recon": ("重建后漂移", "#7a5b93", "D", "-."),
    "label": ("标签监督", "#365a99", "^", "-"),
    "direct": ("廉价直接估计", "#584c82", "D", "-"),
    "full": ("全部记录回归", "#35729a", "^", "-"),
    "truth": ("独立真轨迹", "#283c46", "o", "-"),
    "flat": ("预测零变化", "#75868c", "x", ":"),
    "guard": ("完整修正", "#6b5392", "s", "--"),
    "balanced": ("完整修正 · 均衡配对", "#6b5392", "s", "--"),
    "replacement": ("完整修正 · 有放回", "#b16c27", "D", "-."),
    "kick": ("仅首步随机扰动", "#396fa0", "^", ":"),
}
EXPORT = []


def estimate(values, statistic="mean"):
    values = np.asarray(values, dtype=float)
    assert values.ndim == 1 and len(values) and np.isfinite(values).all()
    reducer = np.mean if statistic == "mean" else np.median
    ix = np.random.default_rng(490).integers(len(values), size=(10000, len(values)))
    lo, hi = np.quantile(reducer(values[ix], axis=1), [.025, .975])
    return float(reducer(values)), float(lo), float(hi)


def point(page, panel, source, arm, x, x_unit, values, y_unit, checkpoint="", statistic="mean"):
    value, lo, hi = estimate(values, statistic)
    EXPORT.append(dict(page=page, panel=panel, archive=source.name, method=arm,
                       checkpoint=checkpoint, x=x, x_unit=x_unit, y=value, lo95=lo, hi95=hi,
                       y_unit=y_unit, statistic=statistic, n_independent=len(values)))
    return x, value, lo, hi


def style():
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"],
                         "pdf.fonttype": 42, "axes.unicode_minus": False,
                         "font.size": 12, "axes.labelsize": 12, "axes.titlesize": 15,
                         "axes.labelcolor": INK, "axes.edgecolor": GRID, "text.color": INK,
                         "xtick.color": GRAY, "ytick.color": GRAY, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False,
                         "xtick.major.size": 3, "ytick.major.size": 0, "savefig.facecolor": "white"})


def page(title, subtitle, number):
    fig = plt.figure(figsize=(13, 7.15), facecolor="white")
    fig.text(.075, .925, title, fontsize=24, weight="bold")
    fig.text(.075, .858, subtitle, color=GRAY, fontsize=12.5)
    fig.text(.957, .935, f"{number} / 6", ha="right", color=GRAY, fontsize=10)
    return fig


def axes(fig, rect, title, ylabel=None, xlabel=None):
    ax = fig.add_axes(rect)
    ax.set_title(title, loc="left", pad=12, fontweight="bold")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=.8)
    if ylabel:
        ax.set_ylabel(ylabel, labelpad=8)
    if xlabel:
        ax.set_xlabel(xlabel, labelpad=8)
    return ax


def legend(fig, arms, y=.775, names=None):
    handles = []
    for arm in arms:
        name, color, marker, line = STYLES[arm]
        handles.append(Line2D([], [], color=color, marker=marker, linestyle=line, lw=2,
                              ms=6, label=(names or {}).get(arm,name)))
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(.073, y),
               ncol=len(handles), frameon=False, fontsize=11, columnspacing=1.7, borderaxespad=0)


def curve(ax, arm, points, band=True):
    x, y, lo, hi = np.array(points).T
    _, color, marker, line = STYLES[arm]
    if band:
        ax.fill_between(x, lo, hi, color=color, alpha=.11, linewidth=0)
    else:
        ax.vlines(x, lo, hi, color=color, lw=1.1, alpha=.75)
    ax.plot(x, y, linestyle=line, color=color, marker=marker, ms=6, lw=2.1,
            markeredgecolor="white", markeredgewidth=.7)


def finish(fig, book, name, notes):
    fig.add_artist(Line2D([.075,.955],[.146,.146], transform=fig.transFigure, color=GRID, lw=1))
    for i, note in enumerate(notes):
        fig.text(.075, .103-.042*i, note, size=10, color=GRAY)
    book.savefig(fig)
    fig.savefig(FIGS / (name+".png"), dpi=175)
    plt.close(fig)


def learning(book):
    arms = ("ar","mmd","mmd_match")
    keys = ["n","family","seed","arm","budget","step"]
    scores = pd.read_csv(OLD/"scores.csv", usecols=keys+["angle","free_w1"])
    selected = scores[(scores.angle==.5)&(scores.budget==1024)&scores.arm.isin(arms)]
    grouped = selected.groupby(keys).free_w1
    assert grouped.size().eq(6).all()
    cells = grouped.mean().reset_index().merge(pd.read_csv(OLD/"cost.csv")[keys+["train_seconds"]],
                                               on=keys, validate="one_to_one")
    fig = page("512 步之后，漂移与同核 MMD 的误差差距缩小",
               "监测角 π/8，每个训练控制 1,024 次制备。纵轴为留出条件上的半链纠缠熵分布误差，越低越好。",1)
    legend(fig, arms)
    left = axes(fig,[.077,.257,.39,.40],"四种规模合并","分布误差 W1（bit）","已完成训练步数")
    right = axes(fig,[.565,.257,.38,.40],"8 比特的实测训练计时","分布误差 W1（bit）","训练循环耗时（秒，中位数）")
    for arm in arms:
        for ax, subset, panel in [(left,cells,"steps_all_sizes"),(right,cells[cells.n==8],"seconds_8q")]:
            points=[]
            for step,g in subset[subset.arm==arm].groupby("step"):
                v=g.groupby("seed").free_w1.mean().sort_index()
                assert len(v)==8
                x=step if ax is left else g.train_seconds.median()
                points.append(point(1,panel,OLD,arm,x,"steps" if ax is left else "median seconds",
                                    v,"W1 bit",step))
            assert [p[0] for p in points]==sorted(p[0] for p in points)
            curve(ax,arm,points)
    left.set_xticks([0,512,1024,1536,2048])
    right.set_xticks([0,10,20,30,40])
    for ax in (left,right):
        ax.set_ylim(.20,1.12)
    finish(fig,book,"01_training",[
        "圆点等标记对应 0、64、512、1,024、2,048 步。带状区间为按 8 个种子重抽的逐点 95% 区间，连线仅连接检查点。",
        "右图按同一步数对照五类线路，横坐标取 40 次拟合耗时中位数，纵坐标按种子等权平均。步长匹配 MMD 使用漂移的更新长度。"])


def tail_samples():
    rules=json.loads((TAIL/"selection.json").read_text(encoding="utf8"))
    records=[]; shifts=[]
    for folder in sorted((TAIL/"confirm").iterdir()):
        n_text,family,seed=folder.name.split("-")
        n=int(n_text[:-1]); seed=int(seed)
        with np.load(folder/"meta.npz") as meta:
            ref=np.sort(meta["reference"],axis=-1)
            ev=meta["test"]
        assert ref.shape==(6,384) and np.array_equal(ev[:3,2:],ev[3:,2:])
        def shift(ordered):
            return abs(ordered[:3]-ordered[3:]).mean()
        shifts.append((seed,"truth",shift(ref)))
        for arm in ("ar","mmd"):
            rule=rules[str(n)]
            rate,stop=rule["main"][arm]
            assert stop==1
            with np.load(folder/f"fit-rec-{arm}-{rate}.npz") as fit:
                samples=np.sort(fit["entropy"],axis=-1)
                for i,fraction in enumerate((.5,1)):
                    records.append((n,seed,family,arm,fraction*CAP[n],abs(samples[i]-ref).mean()))
            rate,k=rule["app"][arm]
            with np.load(folder/f"fit-rec-{arm}-{rate}.npz") as fit:
                shifts.append((seed,arm,shift(np.sort(fit["entropy"][k],axis=-1))))
    d=pd.DataFrame(records,columns=["n","seed","family","arm","cap","error"])
    assert len(d)==240*4
    return d,pd.DataFrame(shifts,columns=["seed","arm","shift"])


def timed(book, data):
    fig=page("相同训练时限下，结果随比特数改变",
             "新种子独立确认。两种方法各自在开发集选择学习率；这里沿用各自满时限配置，比较中点和终点。",2)
    legend(fig,("ar","mmd"))
    for i,(n,g) in enumerate(data.groupby("n")):
        ax=axes(fig,[.075+.229*i,.267,.188,.397],f"{n} 比特","分布误差 W1（bit）" if i==0 else None,
                "训练时限（秒）")
        for arm in ("ar","mmd"):
            pts=[]
            for cap,rows in g[g.arm==arm].groupby("cap"):
                v=rows.groupby("seed").error.mean().sort_index()
                assert len(v)==12
                pts.append(point(2,f"{n}q",TAIL,arm,cap,"seconds cap",v,"W1 bit"))
            curve(ax,arm,pts,band=False)
        cap=CAP[n]
        ax.set_xticks([cap/2,cap],[f"{cap/2:g}",str(cap)])
        ax.set_xlim(.38*cap,1.12*cap)
        if i:
            ax.tick_params(labelleft=False)
    groups=data.groupby(["n","arm","cap","seed"]).error.mean().groupby(level=[0,1,2])
    bounds=np.array([estimate(v) for _,v in groups])
    ymin=np.floor((bounds[:,1].min()-.02)*10)/10
    ymax=np.ceil((bounds[:,2].max()+.02)*10)/10
    for ax in fig.axes:
        ax.set_ylim(ymin,ymax)
    finish(fig,book,"02_equal_time",[
        "各面板采用同一纵轴。误差线为 12 个独立种子的逐点 95% 区间；每个种子先平均五类线路和六个测试条件。",
        "满时限跨规模平均 W1 为漂移 0.3365、MMD 0.3673 bit。时限只覆盖训练更新，数据制备和评分另计。"])


def bell(book):
    names={"A":"ar","B":"mmd","C":"recon","label":"label"}
    summary=pd.read_csv(BELL/"summary.csv")
    d=summary[(summary.profile=="L1")&summary.arm.isin(names)]
    snapshots=[]
    for p in BELL.glob("*-1048576-*-*-L1.json"):
        j=json.loads(p.read_text(encoding="utf8"))
        arm=j["job"]["arm"]
        if arm not in names:
            continue
        for order,k in enumerate(("0","8","32","128","end")):
            rec=j["end"] if k=="end" else j["snapshots"][k]
            snapshots.append((j["job"]["seed"],arm,order,rec["model"],rec["rmse"]))
    ss=pd.DataFrame(snapshots,columns=["seed","arm","order","model","rmse"])
    fig=page("Bell 源的测量投入增加，标签监督的误差下降最明显",
             "8 个开发源。纵轴为未见控制上四项 Pauli 二阶矩的均方根误差（RMSE），越低越好。",3)
    legend(fig,names.values(),names={"ar":"直接归一化漂移","mmd":"直接同核 MMD"})
    left=axes(fig,[.077,.257,.39,.40],"按实际使用的目标源启动数","二阶矩误差 RMSE","平均目标源启动数（对数刻度）")
    right=axes(fig,[.565,.257,.38,.40],"最高预算单次训练的检查点","二阶矩误差 RMSE","平均模型制备数（次）")
    for raw,arm in names.items():
        pts=[]
        for cap,rows in d[d.arm==raw].groupby("budget"):
            assert len(rows)==32 and rows.seed.nunique()==8
            v=rows.groupby("seed").rmse.mean().sort_index()
            pts.append(point(3,"actual_source_starts",BELL,arm,rows.target.mean(),"mean source starts",
                             v,"RMSE",cap))
        curve(left,arm,pts,band=False)
        pts=[]
        for i,rows in ss[ss.arm==raw].groupby("order"):
            assert len(rows)==32 and rows.seed.nunique()==8
            v=rows.groupby("seed").rmse.mean().sort_index()
            pts.append(point(3,"actual_model_preparations",BELL,arm,rows.model.mean(),"mean model preparations",
                             v,"RMSE",("0","8","32","128","end")[i]))
        curve(right,arm,pts,band=False)
    left.set_xscale("log",base=2)
    left.set_xticks([16384,65536,154400,1048576],["1.64 万","6.55 万","15.4 万","104.9 万"])
    left.tick_params(axis="x",labelsize=10)
    right.set_xscale("symlog",base=2,linthresh=2000)
    right.set_xticks([0,4000,16000,64000,256000],["0","4 千","1.6 万","6.4 万","25.6 万"])
    for ax in [left,right]:
        ax.set_ylim(.085,.264)
        ax.set_yticks([.10,.15,.20,.25])
    finish(fig,book,"03_shot_cost",[
        "左图每条线的三个终点对应 16,384、65,536、1,048,576 次目标启动上限；横轴按实际账单计数。直接漂移和 MMD 会先触及模型端上限。",
        "右图取最高目标预算，横轴在 2,000 次后为对数刻度。源内平均两种接口和两种初值，误差线按源重抽；逆线路调用单独记账。"])


def hpoint(ax, page_id, panel, src, arm, y, values, unit, digits=1):
    _,v,l,h=point(page_id,panel,src,arm,y,"category index",values,unit)
    _,color,marker,_=STYLES[arm]
    ax.plot([l,h],[y,y],color=color,lw=2)
    ax.plot(v,y,marker=marker,color=color,ls="none",ms=7)
    ax.annotate(f"{v:.{digits}f}",(h,y),xytext=(6,0),textcoords="offset points",
                ha="left",va="center",color=INK,fontsize=10)


def outcome(book, shifts):
    byseed=pd.read_csv(TAIL/"by_seed.csv").set_index("seed")
    pairs=pd.read_csv(TAIL/"control_response.csv")
    assert len(pairs)==720 and len(byseed)==12
    means=pairs.groupby("seed")
    fig=page("控制参数改变时，两种生成器都低估了系综的变化",
             "π/8 下共 720 对留出控制。每对保持种子、线路、比特数和深度相同，只更换控制参数。",4)
    rects=[[.147,.265,.193,.425],[.446,.265,.195,.425],[.738,.265,.211,.425]]
    a,b,c=[axes(fig,rect,title,xlabel=label) for rect,title,label in zip(rects,
        ["占比预测误差","变化量预测误差","实际或预测的变化幅度"],
        ["平均绝对误差（百分点）","平均绝对误差（百分点）","平均绝对变化（百分点）"])]
    arms=("ar","mmd","direct","full","flat","truth")
    col={"ar":"app_ar_mae","mmd":"app_mmd_mae","direct":"mae_direct","full":"mae_full"}
    for i,arm in enumerate(arms):
        y=len(arms)-1-i
        if arm in col:
            hpoint(a,4,"proportion_MAE",TAIL,arm,y,100*byseed[col[arm]],"pp MAE")
        if arm!="truth":
            hpoint(b,4,"change_MAE",TAIL,arm,y,100*byseed["response_mae_"+arm],"pp MAE")
        if arm!="flat":
            v=means["delta_"+arm].apply(lambda x:abs(x).mean())
            hpoint(c,4,"change_magnitude",TAIL,arm,y,100*v,"pp absolute change")
        else:
            hpoint(c,4,"change_magnitude",TAIL,arm,y,np.zeros(len(byseed)),"pp absolute change")
    for ax,end in zip((a,b,c),(42,37,35)):
        ax.set_xlim(-.7,end)
        ax.set_yticks(range(6),[STYLES[k][0] for k in reversed(arms)] if ax is a else [""]*6)
        ax.set_ylim(-.4,5.6)
        ax.grid(axis="x",color=GRID,alpha=.5)
        ax.xaxis.set_major_locator(FixedLocator(np.arange(0,end,10)))
        ax.tick_params(axis="y",pad=8)
    sh=shifts.groupby(["arm","seed"])["shift"].mean()
    for arm in ("truth","ar","mmd"):
        point(4,"between_control_distributions",TAIL,arm,0,"all pairs",sh.loc[arm],"W1 bit")
    shift_note="整个熵分布的平均移动距离 W1（事后分析）为真轨迹 %.4f、漂移 %.4f、MMD %.4f bit。" % tuple(
        sh.loc[k].mean() for k in ("truth","ar","mmd"))
    finish(fig,book,"04_control_response",[
        "前两图的误差越低越好；右图以真轨迹为参照。各点按 12 个种子等权汇总，横线为逐项 95% 区间。漂移及 MMD 均采用占比任务的锁定配置。",
        shift_note+"  两批真轨迹所估的占比变化平均相差 2.45 个百分点。"])


def deployment(book):
    d=pd.read_csv(TAIL/"deployment_cost.csv").query("role=='app'").copy()
    d["method"]=d.method.replace({"full_records":"full"})
    byseed=pd.read_csv(TAIL/"by_seed.csv").set_index("seed")
    columns={"ar":"app_ar_mae","mmd":"app_mmd_mae","direct":"mae_direct","full":"mae_full"}
    fig=page("预测低纠缠占比时，廉价直接估计用更少记录取得更低误差",
             "同一批 240 个确认组合。每个组合包含六个留出控制；各方法使用开发集锁定的配置。",5)
    rects=[[.146,.267,.208,.40],[.455,.267,.192,.40],[.747,.267,.191,.40]]
    a,b,c=[axes(fig,r,t,xlabel=l) for r,t,l in zip(rects,
          ("占比预测误差","源测量记录成本","单组模拟部署耗时"),
          ("平均绝对误差（百分点）","每组平均记录数（万条）","每组耗时中位数（秒）"))]
    for i,(arm,col) in enumerate(columns.items()):
        y=3-i
        g=d[d.method==arm]
        assert len(g)==240 and g.seed.nunique()==12
        hpoint(a,5,"deployment_MAE",TAIL,arm,y,byseed[col]*100,"pp MAE")
        counts=g.groupby("seed").train_shots.mean()
        hpoint(b,5,"records_per_deployment",TAIL,arm,y,counts/10000,"10k records",2)
        v=g.total_s.median(); lo,hi=g.total_s.quantile([.25,.75])
        _,color,marker,_=STYLES[arm]
        c.plot([lo,hi],[y,y],color=color,lw=2)
        c.plot(v,y,marker=marker,color=color,ms=7)
        c.annotate(f"{v:.1f}",(hi,y),xytext=(5,0),textcoords="offset points",va="center",fontsize=10)
        EXPORT.append(dict(page=5,panel="deployment_time",archive=TAIL.name,method=arm,checkpoint="app",
                           x=y,x_unit="category index",y=v,lo95=None,hi95=None,q25=lo,q75=hi,
                           arithmetic_mean=g.total_s.mean(),y_unit="seconds",statistic="median of 240 cells",
                           n_independent=12))
    for ax in (a,b,c):
        ax.set_ylim(-.55,3.6)
        ax.set_yticks(range(4),[STYLES[k][0] for k in reversed(columns)] if ax is a else [""]*4)
        ax.grid(axis="x",color=GRID,alpha=.5)
        ax.tick_params(axis="y",pad=8)
    a.set_xlim(0,42)
    b.set_xlim(0,7)
    c.set_xlim(left=0,right=d.groupby("method").total_s.quantile(.75).max()*1.32)
    finish(fig,book,"05_deployment_cost",[
        "左图为种子均值与 95% 区间。中图按全部组合等权，8 比特的廉价估计器查开发频率表，其余规模仅使用 π/8 的记录。",
        "右图横线为 240 个组合的四分位范围。计入模拟制备、重建、训练、生成及评分；开发选参、独立真值另计。部分计时极长，故展示中位数。"])


def escape(book):
    th=pd.read_csv(MUB/"theory.csv").query("test=='axis'").sort_values("value")
    events=pd.read_csv(MUB/"events.csv")
    data=pd.read_csv(GRAPH/"seeds.csv").query("case=='base'")
    fig=page("理想对称卡点会拖慢原版漂移，一次随机扰动也能恢复模式",
             "两组无噪声实验都使用五比特系统。左图观察离开卡点的时间，右图观察已找到多少个目标模式。",6)
    left=axes(fig,[.077,.257,.39,.42],"初始偏差与脱困步数","首次离开卡点的步数","初始角度（弧度，对数刻度）")
    right=axes(fig,[.57,.257,.375,.42],"32 个粒子对 32 个等权模式","已覆盖模式数（最多 32）","已完成训练步数")
    for arm,col in (("ar","ar"),("guard","guard")):
        x=.025/th.value.to_numpy()
        color=STYLES[arm][1]
        left.plot(x,th["predicted_"+col],color=color,linestyle="--",lw=2)
        vals=[]
        for _,r in th.iterrows():
            v=events[(events["case"]=="axis-"+str(int(r.value)))&(events.arm==arm)]["exit"].dropna()
            assert len(v)==16 and np.median(v)==r["observed_"+col]
            pts=point(6,"escape_time",MUB,arm,.025/r.value,"initial angle radians",v,"steps",statistic="median")
            EXPORT.append(dict(page=6,panel="escape_prediction",archive=MUB.name,method=arm,checkpoint="theory",
                               x=.025/r.value,x_unit="initial angle radians",y=r["predicted_"+col],lo95=None,hi95=None,
                               y_unit="steps",statistic="theory",n_independent=0))
            vals.append(pts[1])
        left.scatter(x,vals,color="white",edgecolor=color,s=42,linewidth=1.8,zorder=3)
    left.set_xscale("log",base=2)
    left.set_xticks([.025/128,.025/32,.025/8,.025/4],["0.000195","0.000781","0.003125","0.00625"])
    left.tick_params(axis="x",labelsize=10)
    left.set_ylim(-4,102)
    left.legend([Line2D([],[],ls="--",marker="o",mfc="white",color=STYLES[k][1]) for k in ("ar","guard")],
                ["原版漂移","完整修正"],loc="upper right",frameon=False,fontsize=10)
    for arm,k in (("ar","ar"),("balanced","guard_balanced"),("replacement","guard_iid"),("kick","first_noise")):
        g=data[data.arm==k].sort_values("seed")
        assert len(g)==24
        pts=[point(6,"covered_modes",GRAPH,arm,step,"steps",g[col],"modes") for step,col in
             [(32,"modes_at_32"),(64,"modes_at_64"),(160,"modes")]]
        curve(right,arm,pts,band=False)
    right.set_xticks([32,64,96,128,160])
    right.set_ylim(-2,35)
    right.set_yticks([0,8,16,24,32])
    handles=[Line2D([],[],color=STYLES[k][1],marker=STYLES[k][2],ls=STYLES[k][3],label=STYLES[k][0])
             for k in ("ar","balanced","replacement","kick")]
    right.legend(handles=handles,loc="center right",fontsize=9,frameon=True,edgecolor="none",facecolor="white")
    finish(fig,book,"06_symmetric_trap",[
        "左图虚线为理论预测，空心点为 16 个种子的实测中位数。沿指定方向的初始偏差每减半，原版约多用 13 步离开卡点。",
        "右图为 24 个种子的均值及逐点 95% 区间，保真度达 0.8 计为覆盖。160 步时完整均衡修正为 31.92 个，仅首步随机扰动为 31.71 个。"])


def main():
    style()
    FIGS.mkdir(parents=True,exist_ok=True)
    PDF.parent.mkdir(parents=True,exist_ok=True)
    data,shifts=tail_samples()
    with PdfPages(PDF,metadata={"Title":"量子漂移实验：资源曲线与核心结果"}) as book:
        learning(book)
        timed(book,data)
        bell(book)
        outcome(book,shifts)
        deployment(book)
        escape(book)
    pd.DataFrame(EXPORT).to_csv(FIGS/"plot_data.csv",index=False,encoding="utf-8-sig")
    print(PDF)


if __name__=="__main__":
    main()
