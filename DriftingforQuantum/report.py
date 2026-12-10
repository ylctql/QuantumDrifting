"""Compile the Chinese report, learning curves and auditable aggregate tables."""
import base64
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"
ORDER=["drift","drift_weighted","mmd","sinkhorn","ratio"]
NAMES={"drift":"局部漂移","drift_weighted":"加权局部漂移","mmd":"MMD","sinkhorn":"Sinkhorn","ratio":"直接概率比"}
CASES={(6,"modes"):"6 比特双峰",(8,"modes"):"8 比特双峰",(6,"parity"):"6 比特偶校验",
       (8,"parity"):"8 比特偶校验",(8,"blocks"):"8 比特四分支"}
COLORS={"drift":"#a63c29","drift_weighted":"#cb7930","mmd":"#345d98","sinkhorn":"#705492","ratio":"#007765"}


def validate(filename,trials):
    df=pd.read_csv(OUT/filename)
    assert len(df)==trials*7
    group=["stage","task","n","method","seed","lr","scale"]
    assert not df.duplicated(group+["step"]).any()
    assert df.groupby(group).size().eq(7).all()
    assert set(df.step)=={0,5,10,20,40,60,80}
    assert df.tv.between(-1.e-12,1+1.e-12).all()
    assert df.select_dtypes("number").notna().all().all()
    assert np.all(df.shots==np.where(df.stage=="oracle",0,df.step*1024))
    parity=df[df.task=="parity"]
    assert (1-parity.even-parity.tv<1.e-9).all()
    assert ((df.mode_mass-df.target_mode_mass).abs()-df.tv<1.e-9).all()
    assert df[df.step==0].groupby(["task","n","seed"]).tv.nunique().max()==1
    return df


def table(data,step):
    data=data[data.step==step]
    rows=[]
    for (n,t),title in CASES.items():
        g=data[(data.n==n)&(data.task==t)]
        if g.empty:
            continue
        means=g.groupby("method").tv.mean()
        best=means.idxmin()
        cells=[f"<th>{title}</th>"]
        for m in ORDER:
            if m in means:
                val=f"{means[m]:.3f}"
                cells.append(f"<td>{'<b>'+val+'</b>' if m==best else val}</td>")
        rows.append("<tr>"+''.join(cells)+"</tr>")
    cols=[NAMES[m] for m in ORDER if m in set(data.method)]
    return "<table><thead><tr><th>任务</th>"+''.join(f"<th>{c}</th>" for c in cols)+"</tr></thead><tbody>"+''.join(rows)+"</tbody></table>"


def comparisons(frames):
    rng=np.random.default_rng(1729)
    rows=[]
    for stage,frame,step in frames:
        for (n,t),g in frame[frame.step==step].groupby(["n","task"]):
            x=g.pivot(index="seed",columns="method",values="tv").sort_index()
            assert x.notna().all().all()
            draws=rng.integers(0,len(x),(30000,len(x)))
            for m in ("drift","drift_weighted","ratio"):
                if m not in x:
                    continue
                for baseline in ("mmd","sinkhorn"):
                    dif=(x[m]-x[baseline]).to_numpy()
                    lo,hi=np.quantile(dif[draws].mean(axis=1),[.025,.975])
                    rows.append(dict(stage=stage,n=n,task=t,method=m,baseline=baseline,seeds=len(x),
                        mean_tv=x[m].mean(),baseline_tv=x[baseline].mean(),difference=dif.mean(),
                        ci_low=lo,ci_high=hi,relative_reduction=1-x[m].mean()/x[baseline].mean()))
    return pd.DataFrame(rows)


def figure(long):
    font_names={font.name for font in font_manager.fontManager.ttflist}
    for preferred in ["Microsoft YaHei","Noto Sans CJK SC","DengXian","SimHei"]:
        if preferred in font_names:
            plt.rcParams["font.family"]=preferred
            break
    plt.rcParams.update({"axes.unicode_minus":False,"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(1,3,figsize=(12.8,4.1),sharey=True)
    for ax,task in zip(axes,["modes","parity","blocks"]):
        for m in ORDER:
            sample=long[(long.n==8)&(long.task==task)&(long.method==m)]
            by=sample.groupby("shots").tv
            yy=by.mean(); xx=yy.index.to_numpy()/1024
            ax.plot(xx,yy,color=COLORS[m],lw=1.9,ls="--" if m=="drift_weighted" else "-",marker="o",ms=3)
        ax.axhline(.15,color="#8e9396",ls=":",lw=1)
        ax.set_title(CASES[8,task],fontsize=13)
        ax.set_ylim(0,1)
        ax.set_xticks([0,20,40,60,80])
        ax.set_xlabel("累计训练测量次数（×1,024）")
        ax.grid(axis="y",alpha=.15)
    axes[0].set_ylabel("与目标分布的距离（TV）")
    legend=[Line2D([],[],color=COLORS[m],lw=2,ls="--" if m=="drift_weighted" else "-",label=NAMES[m]) for m in ORDER]
    fig.legend(handles=legend,loc="lower center",ncol=5,frameon=False,bbox_to_anchor=(.5,.007))
    fig.subplots_adjust(bottom=.25,top=.9,left=.065,right=.985,wspace=.18)
    fig.savefig(ROOT/"learning_curves.png",dpi=175,facecolor="white")
    plt.close(fig)


def main():
    trials={"main.csv":256,"controls.csv":160,"tuning.csv":96,"confirmation.csv":500,"tuning2.csv":24,"budget_tune.csv":180,"budget.csv":800}
    loaded={f:validate(f,k) for f,k in trials.items()}
    main=loaded["main.csv"]; conf=loaded["confirmation.csv"]; budget=loaded["budget.csv"]; ctrl=loaded["controls.csv"]
    long=budget[budget.stage.str.startswith("long")]; short=budget[budget.stage.str.startswith("short")]
    for frame,start,end in [(main,501,517),(conf,701,721),(long,901,917),(short,901,917)]:
        assert set(frame.seed)==set(range(start,end))
    dif=comparisons([("primary",main,80),("confirm",conf,80),("budget80",long,80),("budget20",short,20)])
    dif.to_csv(OUT/"paired_intervals.csv",index=False)
    full=long.assign(first=long.shots.where(long.tv<=.15))
    times=full.groupby(["task","n","method","seed"])["first"].min()
    threshold=times.groupby(level=[0,1,2]).agg(seeds="size",hit="count",mean_capped_shots=lambda x:x.fillna(81920).mean())
    threshold.to_csv(OUT/"threshold.csv")
    figure(long)
    png=base64.b64encode((ROOT/"learning_curves.png").read_bytes()).decode()
    dsub=dif[(dif.stage=="budget80")&(dif.baseline=="mmd")&(dif.method.isin(["drift","ratio"]))]
    def interval(n,t,m):
        r=dsub[(dsub.n==n)&(dsub.task==t)&(dsub.method==m)].iloc[0]
        return f'{r.difference:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]'
    intervals=''.join(f'<tr><th>{label}</th><td>{interval(n,t,"drift")}</td><td>{interval(n,t,"ratio")}</td></tr>' for (n,t),label in CASES.items())
    th_rows=[]
    for (n,t),label in CASES.items():
        cells=[f'<th>{label}</th>']
        for m in ORDER:
            r=threshold.loc[t,n,m]
            cells.append(f'<td>{int(r.hit)}/{int(r.seeds)}<br><small>{r.mean_capped_shots:,.0f} 次</small></td>')
        th_rows.append('<tr>'+''.join(cells)+'</tr>')
    th_table='<table><tr><th>任务</th>'+''.join(f'<th>{NAMES[m]}</th>' for m in ORDER)+'</tr>'+''.join(th_rows)+'</table>'
    sub=main[main.seed<509]
    ctrl_table=[]
    for stage,data in [("有限测量",sub),("精确期望",ctrl[ctrl.stage=="oracle"]),("加入奇偶特征",ctrl[ctrl.stage=="aware"])]:
        g=data[(data.task=="parity")&(data.n==8)&(data.step==80)].groupby("method").tv.mean()
        ctrl_table.append('<tr><th>'+stage+'</th>'+''.join(f'<td>{g[m]:.3f}</td>' for m in ["drift","mmd","sinkhorn","ratio"])+'</tr>')
    report=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>量子 Drifting 值得继续吗？有限测量对照实验</title>
<style>body{{font:16px/1.75 "Microsoft YaHei",sans-serif;color:#20282c;max-width:1000px;margin:42px auto 80px;padding:0 20px}}h1{{line-height:1.35;font-size:31px}}h2{{margin-top:38px;font-size:22px;border-bottom:1px solid #ced8d6;padding-bottom:5px}}h3{{font-size:17px}}.decision{{background:#eef5f2;border-left:4px solid #287260;padding:14px 18px}}table{{width:100%;border-collapse:collapse;font-size:14px;margin:12px 0 19px;font-variant-numeric:tabular-nums}}th,td{{text-align:right;border-bottom:1px solid #dce2e2;padding:7px}}th:first-child{{text-align:left}}thead,tr:first-child{{background:#f3f6f5}}small,figcaption{{color:#49595f}}figure{{margin:15px 0}}img{{width:100%}}a{{color:#146a5d}}code{{font-family:Consolas,monospace}}@media print{{body{{margin:0;font-size:10pt}}table,figure,tr{{break-inside:avoid}}h2,h3{{break-after:avoid}}}}</style>
<h1>量子 Drifting 值得继续吗？</h1>
<p>2026 年 11 月 27 日 · 6 与 8 比特 Born machine · 有限测量模拟实验</p>
<p class="decision"><b>决定：暂停把局部漂移扩展到更大电路或真机。保留“用平滑概率比直接更新电路”作为一个独立的小课题。</b> 两种让概率沿相邻比特串移动的做法都没有达到预设门槛。去掉相邻转移和拟合步骤后，双峰任务的结果反而可重复地改善。结论适用于本文的电路、任务和测量预算，量子态系综仍是另一个待验证的问题。</p>
<h2>问题和判断标准</h2>
<p>假定手头只有真实数据样本和量子电路测得的比特串。同样花 81,920 次测量，哪种训练方法更接近目标？主指标是总变差距离 TV，即所有输出概率误差绝对值之和的一半。TV 为 0.15 意味着任一事件的预测概率与真实概率之差最多为 15 个百分点，且有一个事件达到这个差值。</p>
<p>查看主实验前设定的继续条件为：至少一类任务在两个规模上都比 MMD 和 Sinkhorn 各降低 20% 的平均 TV，两项配对差值的 95% 自助法区间均不含零；另一类任务在两个规模上均未比更好的基线差超过 0.03 TV。20% 是我们选择的投入门槛。主实验完成后增加了更换投影、第三类任务和学习率敏感性检查，分开列出。</p>
<h2>做了什么</h2>
<ul><li><b>双峰。</b> 主要概率聚在全零和全一附近，簇权重约为 70% 与 30%。既要生成两簇，还要分配好权重。</li>
<li><b>偶校验。</b> 所有含偶数个 1 的比特串等概率，其他串概率为零。少看任何一位都看不出这个限制，适合检查生成器能否抓住全局规律。</li>
<li><b>四分支迁移。</b> 在复核中换成两个分别纠缠的 4 比特子电路，给两个分支开关设置不同概率，再改变读出前的旋转角。直接沿用双峰调出的设置。</li>
<li><b>公平比较。</b> 每个任务内，各方法用同一种 2n 参数电路、同一初值和同一份由 4,096 个样本构成的训练集。一次更新用 256 个真实样本、256 次未移位电路测量，加 768 次正负参数移位测量。6 比特每个移位电路测 32 次，8 比特测 24 次。目标由电路精确表示的性质经过数值核验。</li>
<li><b>验证和评分。</b> 只用 6 比特的 3 组调参种子选设置，再固定设置用于未参与选择的测试种子与 8 比特迁移。调参和离线打分可使用合成目标的真值，有限测量训练只读取随机样本。成对种子共用数据、初始化和随机数流。每个测试种子同时改变训练集和初始化。</li></ul>
<h2>第一轮：预先指定的主实验</h2><p>每行是 16 组新种子在 81,920 次训练测量后的平均 TV，每种方法有同样四组候选设置。越低越好。加权漂移在下一轮加入。</p>{table(main,80)}
<p>原始局部漂移在四种“任务 × 规模”组合中均落后于 MMD。与 Sinkhorn 相比，8 比特偶校验是一个例外，仅胜过这个单项对照不足以满足继续门槛。</p>
<h2>第二轮：换投影，换数据，换种子</h2><p>20 组全新的种子。新版本保留同样的邻居转移，改用按当前样本密度加权的误差来拟合目标。其他方法沿用第一轮设置。</p>{table(conf,80)}
<p>更换投影改善了部分双峰结果，但没有形成跨规模的优势。直接概率比在三个 8 比特任务上的平均误差均低于两个漂移版本。四分支使用了不同的电路连线和读出旋转。</p>
<h2>第三轮：短预算和长预算分别调参</h2><p>第一轮中，漂移起步较快，但当时各方法都以最终误差选学习率。为检查这是否掩盖了短预算下的优势，每个方法都用相同的十个候选组合，分别按第 20 步和第 80 步选择学习率、是否逐渐减小步长，以及核尺度。再次更换 16 组测试种子。</p>
<h3>20,480 次测量</h3>{table(short,20)}
<h3>81,920 次测量</h3>{table(long,80)}
<figure><img alt="8 比特三类任务上五种训练方法随测量预算变化的平均总变差距离" src="data:image/png;base64,{png}"><figcaption>各点为 16 组种子的平均值。使用针对 80 步选择的设置，点间连线便于阅读。灰色虚线标记 TV = 0.15。短预算专门调参的结果见上表。</figcaption></figure>
<h3>同一随机种子上，误差比 MMD 多了多少？</h3>
<p>正数表示误差更大。方括号为按种子配对重采样 30,000 次得到的逐项 95% 区间，未作多重比较校正。它反映本实验的种子波动，无法约束其他任务或电路。</p>
<table><tr><th>任务</th><th>局部漂移减 MMD</th><th>直接概率比减 MMD</th></tr>{intervals}</table>
<h3>达到同一精度花了多少测量？</h3><p>每格上行为在预算内至少一次达到 TV ≤ 0.15 的组数，下行为到首次达标的平均测量次数。未达标的组按预算上限 81,920 次计，因此下行是截断均值。只在 0、5、10、20、40、60、80 步检查，无法确定两个检查点间的精确达标时间。此阈值是后续诊断，未用来选第一轮赢家。</p>{th_table}
<h2>为什么局部漂移吃亏</h2><p>用最初主实验的相同 8 组种子做两个对照。一个对照去掉采样误差，给优化器完整训练集的经验分布和电路的精确期望。另一个仍限制测量，只把“两个串的奇偶性是否相同”这个额外特征公平地交给所有方法。下表均为 8 比特偶校验的最终 TV。</p>
<table><tr><th>条件</th><th>局部漂移</th><th>MMD</th><th>Sinkhorn</th><th>直接概率比</th></tr>{''.join(ctrl_table)}</table>
<p>局部漂移在精确期望下也能学会相当一部分结构。恢复有限测量后误差明显增大。显式告诉算法目标的奇偶结构也有帮助，但基线同时受益。两项对照支持“采样误差和所选距离均有影响”。移除转移和投影会一起改变更新，单靠这些实验无法把损失全部归因给其中一步。</p>
<h2>复现所需的算法细节</h2>
<p>主任务使用一层逐位 Ry、固定 CNOT 网络、一层逐位 Ry，然后在计算基测量。编号从 0 开始，先由第 0 位扇出至 1 到 n−2 位，再将 0 到 n−2 位逐个异或至第 n−1 位。双峰的首个潜比特为 1 的概率是 0.30，其余是 0.065；偶校验的前 n−1 个潜比特独立均匀，末位固定为 0。四分支另外使用两个星形连线块、0.30 与 0.24 的分支概率，以及 +0.42、−0.30 交替的读出旋转。</p>
<ul><li><b>局部漂移。</b> 用比特翻转核 S 平滑两个样本直方图。在每个串 x 上计算 s(x) = log[(S p̂)(x)+λ] − log[(S q̂)(x)+λ]，λ = 0.05/2ⁿ。每个样本只向相差一位的邻居 y 提议转移，速率为 max(s(y)−s(x),0)/n。相加得到各状态的净流入 b，总和为零。以当前分布沿 b 迈一小步为冻结目标，采用核距离拟合时，参数上升方向与 JᵀKb 成正比，J 是输出概率对参数的导数。训练用参数移位估计这个方向。</li>
<li><b>加权局部漂移。</b> 保留同一个 b，以平滑后的当前概率加底噪作分母，更新方向为 JᵀSᵀ[(Sb)/(S q̂+λ)]。这两种投影都是本研究选定的离散改写。</li>
<li><b>直接概率比。</b> 冻结同一个 s，用参数移位提高模型样本的平均 s，即 Jᵀs。均未平滑且概率均为正时，此式等于反向 KL(q‖p) 的负梯度；有限样本平滑版本是近似更新。概率比学习已有先例，本实验没有建立首创性。</li>
<li><b>基线。</b> MMD 用三个 Hamming 核带宽的平均，两个候选组为 (0.35,1,2.5) 和 (0.75,2,5)。Sinkhorn 用按位差异数除以 n 作为代价，熵正则强度为 0.12 或 0.32，使用交叉输运与自输运的对偶势之差。漂移和直接概率比的两个候选平滑翻转率为 0.10 和 0.22。</li>
<li><b>优化与检查。</b> Adam 的 β 为 0.9、0.999。固定步长候选为 0.035 和 0.09，后续补测加入从 0.035、0.09、0.16 起步并余弦下降至 10% 的设置。检查了稠密矩阵线路对照、靶分布可表示性、净流守恒、相等分布下零流、MMD 与 Sinkhorn 的有限差分，以及测量梯度与精确期望的一致性。</li></ul>
<h2>投入建议和适用范围</h2>
<p>局部漂移未跨过第一轮门槛，换投影和扩大调参范围后也没有取得全面改善。当前证据足以暂停这两个局部漂移实现的扩展。直接概率比适合做下一项小实验，尤其可以检验能否在不枚举全部比特串时保持同样精度，并与已有的概率比训练方法比较。</p>
<p>全部结果来自无硬件噪声的经典电路模拟器，预算统计单次采样，不代表真实设备耗时。为了可核对地打分，选用了可表示的合成任务，最大 8 比特；本实现还缓存稠密核矩阵，内存按 4ⁿ 增长。探索性复核的任务和方案在主实验后决定，不能替代新数据上的验证。没有测试一般量子态系综，也没有验证量子计算优势。</p>
<p>文献依据可查阅 <a href="https://arxiv.org/abs/2602.04770">经典 Drifting</a>、<a href="https://arxiv.org/abs/2610.01355">离散 Wasserstein 漂移</a>、<a href="https://arxiv.org/abs/1804.04168">MMD-QCBM</a>、<a href="https://arxiv.org/abs/1904.02214">Sinkhorn Born machine</a> 和 <a href="https://arxiv.org/abs/2110.04253">QCBM 的分布散度训练</a>。</p>
<p>复现顺序为 <code>python experiment.py</code>、<code>python confirmation.py</code>、<code>python budget_check.py</code>、<code>python report.py</code>。在本目录执行，已有完整轨迹会被跳过。原始数据与预设规则位于 <code>results</code>。解释器为 Python 3.13，依赖 NumPy、Numba、pandas、Matplotlib。</p>
</html>'''
    (ROOT/"report.html").write_text(report,encoding="utf-8")
    print(f"Validated {sum(trials.values())} trials and {sum(trials.values())*7} checkpoints. Wrote report, curves and summary tables.")


if __name__=="__main__":
    main()
