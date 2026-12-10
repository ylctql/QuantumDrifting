"""Validate trial logs and create a self-contained Chinese report and figure."""
import base64
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"
METHODS=["drift","mmd","sinkhorn","ratio"]
NAMES={"drift":"原论文式 Drifting","mmd":"MMD","sinkhorn":"Sinkhorn","ratio":"直接概率比","row":"正文中心差","attract":"仅吸引"}
TASKS={"clusters":"双簇","curve":"连续曲线"}
CASES=[(6,"clusters"),(8,"clusters"),(6,"curve"),(8,"curve")]
COLORS=["#ab482d","#326c9e","#75619c","#007767"]


def load():
    samples=[]; align=[]
    counts={"tune":256,"main":256,"controls":384,"extra_tuning":512,"confirm":480,"transfer":768}
    for file,expected in counts.items():
        records=[json.loads(l) for l in (OUT/(file+".jsonl")).read_text().splitlines()]
        assert len(records)==expected
        assert len({tuple(r[k] for k in ("stage","n","task","seed","method","lr","scale")) for r in records})==expected
        for r in records:
            meta={k:r[k] for k in ("stage","n","task","seed","method","lr","scale")}
            meta["teacher"]=(r["seed"]-8000)//10 if r["stage"]=="transfer" else -1
            assert [x["step"] for x in r["checkpoints"]]==[0,10,20,40,60,80]
            for x in r["checkpoints"]:
                assert x["train_shots"]==x["step"]*({"oracle":0,"more":4096}.get(r["stage"],1024))
                assert all(np.isfinite(x[k]) for k in ("w2","readout32_w2","bit_tv"))
                assert 0<=x["bit_tv"]<=1 and min(x["w2"],x["readout32_w2"])>=0
                samples.append({**meta,**x})
            align.extend({**meta,**x} for x in r["alignment"])
    d=pd.DataFrame(samples)
    assert d[d.step==0].groupby(["stage","task","n","seed"]).w2.nunique().max()==1
    tr=d[d.stage=="transfer"]
    assert tr.groupby(["n","task","teacher","method","step"]).size().eq(4).all()
    return d,pd.DataFrame(align)


def comparisons(d):
    rng=np.random.default_rng(5560)
    results=[]
    for stage in ("main","confirm","transfer"):
        frame=d[(d.stage==stage)&(d.step==80)]
        for (n,t),part in frame.groupby(["n","task"]):
            for metric in ["w2","bit_tv","readout32_w2"]:
                units="teacher" if stage=="transfer" else "seed"
                h=part.pivot_table(index=units,columns="method",values=metric)
                assert h.notna().all().all()
                idx=rng.integers(len(h),size=(30000,len(h)))
                for m in h.columns:
                    if m=="drift":
                        continue
                    diff=(h.drift-h[m]).to_numpy()
                    low,hi=np.quantile(diff[idx].mean(1),[.025,.975])
                    results.append(dict(stage=stage,n=n,task=t,metric=metric,comparison=m,
                        paired_units=len(h),drift=h.drift.mean(),baseline=h[m].mean(),
                        difference=diff.mean(),ci_low=low,ci_high=hi,relative_gain=1-h.drift.mean()/h[m].mean(),
                        units_drift_wins=(diff<0).sum()))
    return pd.DataFrame(results)


def table(df,stage,metric="w2",methods=METHODS):
    d=df[(df.step==80)&(df.stage==stage)]
    rows=[]
    for n,t in CASES:
        h=d[(d.n==n)&(d.task==t)].groupby("method")[metric].mean().loc[methods]
        cells=[f"<th>{n} 比特 · {TASKS[t]}</th>"]
        for m in methods:
            val=f"{h[m]:.3f}"
            cells.append(f"<td>{'<b>'+val+'</b>' if h[m]==h.min() else val}</td>")
        rows.append("<tr>"+''.join(cells)+"</tr>")
    return "<table><thead><tr><th>任务</th>"+''.join(f"<th>{NAMES[m]}</th>" for m in methods)+"</tr></thead><tbody>"+''.join(rows)+"</tbody></table>"


def make_plot(d):
    fonts={a.name for a in font_manager.fontManager.ttflist}
    for font in ["Microsoft YaHei","Noto Sans CJK SC","SimHei"]:
        if font in fonts:
            plt.rcParams["font.family"]=font
            break
    plt.rcParams.update({"font.size":10,"axes.unicode_minus":False,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(2,2,figsize=(9.3,6.1),sharex=True,sharey=True)
    for ax,(n,t) in zip(axes.ravel(),CASES):
        subset=d[(d.stage=="transfer")&(d.n==n)&(d.task==t)]
        for m,c in zip(METHODS,COLORS):
            g=subset[subset.method==m].groupby(["teacher","train_shots"]).w2.mean().unstack()
            xx=g.columns.to_numpy()/1024
            mean=g.mean(); se=g.sem()
            ax.plot(xx,mean,color=c,lw=2,marker="o",ms=3,label=NAMES[m])
            ax.fill_between(xx,mean-se,mean+se,color=c,alpha=.09,linewidth=0)
        ax.set_title(f"{n} 比特 · {TASKS[t]}")
        ax.set_xticks([0,20,40,60,80]); ax.grid(axis="y",alpha=.18)
    for ax in axes[1]:
        ax.set_xlabel("训练测量次数（×1,024）")
    for ax in axes[:,0]:
        ax.set_ylabel(r"连续输出分布误差 $W_2$")
    h,l=axes[0,0].get_legend_handles_labels()
    fig.legend(h,l,ncol=4,loc="lower center",frameon=False)
    fig.subplots_adjust(top=.94,bottom=.15,left=.095,right=.98,hspace=.25,wspace=.14)
    fig.savefig(ROOT/"curves.png",dpi=165); plt.close(fig)


def main():
    d,a=load(); intervals=comparisons(d)
    intervals.to_csv(OUT/"paired_differences.csv",index=False)
    summary=d[~d.stage.isin(["tune","extended"])].groupby(["stage","n","task","method","step"])[["w2","readout32_w2","bit_tv"]].agg(["mean","std","count"])
    summary.to_csv(OUT/"summary.csv")
    a.groupby(["stage","n","task","method","step"])[["field_cos","grad_cos"]].agg(["mean","std","count"]).to_csv(OUT/"alignment.csv")
    make_plot(d)
    pic=base64.b64encode((ROOT/"curves.png").read_bytes()).decode()
    cells=[]
    for n,t in CASES:
        entries=[]
        for m in METHODS[1:]:
            g=intervals.query("stage=='transfer' and metric=='w2' and n==@n and task==@t and comparison==@m").iloc[0]
            entries.append(f"<td>{g.difference:+.3f} [{g.ci_low:+.3f}, {g.ci_high:+.3f}]</td>")
        cells.append(f"<tr><th>{n} 比特 · {TASKS[t]}</th>"+''.join(entries)+"</tr>")
    ct="<table><tr><th>任务</th><th>减 MMD</th><th>减 Sinkhorn</th><th>减直接概率比</th></tr>"+''.join(cells)+"</table>"
    h=d[(d.step==80)&d.seed.isin(range(1201,1209))&(d.method=="drift")].pivot_table(index=["n","task"],columns="stage",values="w2")
    control="<table><tr><th>任务</th><th>主设置</th><th>同预算，8 个潜变量</th><th>四倍测量</th><th>精确读数和梯度</th></tr>"
    for n,t in CASES:
        control+=f"<tr><th>{n} 比特 · {TASKS[t]}</th>"+''.join(f"<td>{h.loc[(n,t),s]:.3f}</td>" for s in ["main","batch8","more","oracle"])+"</tr>"
    control+="</table>"
    align=a[a.method=="drift"].groupby("stage")[["field_cos","grad_cos"]].mean()
    report=f'''<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>量子吸引–排斥 Drifting 对照实验</title>
<style>body{{max-width:970px;margin:42px auto 72px;padding:0 20px;color:#243039;font:16px/1.78 "Microsoft YaHei",sans-serif}}h1{{font-size:30px;line-height:1.35}}h2{{font-size:22px;margin-top:32px;border-bottom:1px solid #d7dfdf;padding-bottom:4px}}h3{{font-size:17px}}.decision{{padding:13px 18px;background:#eef5f3;border-left:4px solid #067667}}table{{border-collapse:collapse;width:100%;font-size:14px;margin:12px 0 16px;font-variant-numeric:tabular-nums}}th,td{{padding:7px;text-align:right;border-bottom:1px solid #dce3e2}}th:first-child{{text-align:left}}thead,tr:first-child{{background:#f0f4f4}}figure{{margin:15px 0}}img{{width:100%}}figcaption,small{{color:#54626a}}a{{color:#00685d}}code{{font-family:Consolas,monospace}}@media print{{body{{margin:0;font-size:10pt}}figure,table,tr{{break-inside:avoid}}h2,h3{{break-after:avoid}}}}</style></head><body>
<h1>保留原论文吸引–排斥机制后，量子 Drifting 表现怎样？</h1><p>2026 年 11 月 28 日 · 6 和 8 比特测量模拟 · 配对比较</p>
<p class="decision"><b>建议保留为对照方法，暂缓扩为通用研究主线或真机项目。</b> 四种方法都能训练相同的量子生成器。Drifting 在 8 比特双簇任务上优于 MMD，但换目标以后，它在连续输出上的误差和 Sinkhorn、直接概率比很接近。8 比特双簇的原始比特串误差仍有改善，这是值得保留的具体发现。</p>
<h2>这次的生成样本是什么</h2><p>给量子电路一个潜变量 z，多次制备和测量同一个电路。一次测量得到一个比特串，它同时给出每一位、每一对相邻配对位和总奇偶性的正负值。求平均后得到一个连续向量 x。不同 z 对应不同的向量，构成要学习的点云。训练时只给模型真实点云的样本，隐藏真实点与 z 的对应关系。</p>
<p>双簇任务的潜变量包含一个两值分支和两项连续扰动。曲线任务的潜变量来自一个连续变化的角度。目标向量由同结构、不同参数的电路精确生成，因此模型具备表示真值的能力。潜变量的分布已知，四种方法共用。两类任务测的是拟合点云分布的能力。</p>
<h2>论文的机制怎样保留下来</h2><p>对于每个模型样本，把真实样本和其他生成样本分别作为正、负样本。按照原论文算法 2，用欧氏距离的指数计算权重，对行和列分别做 softmax，取两者的几何平均，并屏蔽样本自身。若第 i 行的正负权重总和为 a⁺ 和 a⁻，则漂移等于 a⁺a⁻ 乘以“正样本加权中心减负样本加权中心”。坐标在共同的观测量空间中，因此一次位移可以同时改变多个特征。</p>
<p>每个 z 的目标是冻结的 x(z)+Vᵢ。电路只对同一个 z 的预测求梯度，梯度由独立的正负参数移位测量估计。按附录 A.6 对特征和各温度的漂移做归一化。两组候选温度是论文使用的 (0.02,0.05,0.2) 与更宽的 (0.10,0.25,0.60)。本实验用可同时读出的量子观测量替代图像特征编码器。</p>
<p>作为等预算对照，MMD 用多带宽高斯核匹配两组点，Sinkhorn 用带熵正则和自成本校正的输运距离，直接概率比用连续特征的高斯核密度估计，沿冻结的 log(数据密度/模型密度) 对查询点的梯度更新。各方法看到相同的连续样本。后者与上次在比特串直方图上计算概率比的做法共享原则，本次用连续核估计适配新输出。<a href="https://arxiv.org/html/2602.04770v3">原论文第 3 节、算法 2 与附录 A.6</a></p>
<h2>预算与评分</h2><ul><li>每轮取 16 个潜变量，每个潜变量用 32 次基础测量估计 x。8 个电路参数各做正、负移位，每个移位用 2 次测量。每轮总量 16 × (32 + 8 × 2 × 2) = 1,024，80 轮为 <b>81,920 次</b>。四种方法共用训练数据、初始化、潜变量和测量随机数流。</li>
<li>每组训练数据有 2,048 个预先给定的干净目标向量，每轮采样 16 个。训练预算包含生成器前向与全部梯度测量。准备目标数据、选择超参数以及离线打分的资源单列，不计入单次训练预算。</li>
<li>主指标用 128 个未参与训练的潜变量算出两组精确连续输出，隐去配对后作全局最优匹配，再计算每个观测量的均方根偏差。记为 W₂，值越小越好。真值和预测使用同一组评估潜变量来减少抽样波动。评估还分别观察每个 z 只测 32 次时的输出误差、以及单次测量的比特串分布 TV。TV 与 W₂ 的数值尺度不同。</li>
<li>事先决定，若要推进为通用主线，至少一类任务在两个规模上都要比三个对照各降低 20% 的平均 W₂，每一项配对 95% 区间均不含零，另一类任务在两个规模上都不能比最好对照差超过 0.03。20% 是投入门槛。检验按平均误差和配对区间分别判断。</li></ul>
<h2>第一轮与独立复验</h2><p>首轮每项使用 16 个独立于调参的种子。四种方法分别用四组设置调参，在两个任务、两个规模上分别选取最低验证误差。以下表格均报告平均 W₂。</p>{table(d,"main")}
<p>首轮四种方法均选到最高学习率 0.12，因此再向上补测 0.24 和 0.40。各方法都用 4 个调参种子、8 个候选设置，然后用 20 个新种子复验。初始结果不并入复验。最后两列为额外实验，分别保留正文的独立归一化中心差，以及在算法 2 权重下仅保留吸引位移。两种变体独立调参。</p>{table(d,"confirm",methods=METHODS+["row","attract"])}
<p>8 比特双簇的完整 Drifting 从仅吸引的 0.205 降到 0.154，说明排斥项对此目标有帮助。8 比特曲线则为 0.244 与 0.242。这个差别表明排斥项的收益与数据形状有关。部分基线在扩大的网格中仍选到了 0.40；这些比较覆盖了列出的设置。</p>
<h2>把超参数锁定，再换一批目标</h2><p>看到单一双簇目标上的改善后，额外生成每类 12 个新目标。每个目标改变教师电路的角度，并改变簇权重与宽度或曲线的相位。每个目标重复训练 4 次，每个规模和任务共 48 组。四种方法直接沿用上一轮的超参数。以下结果来自这项后续检验。</p>{table(d,"transfer")}
<figure><img alt="四个任务规模组合在新目标上的误差随测量次数变化" src="data:image/png;base64,{pic}"><figcaption>每条线先对同一目标的 4 次训练取平均，再对 12 个目标取平均。阴影为目标间均值的一个标准误。</figcaption></figure>
<p>下表为 Drifting 误差减去各对照的误差。负数表示 Drifting 更好。方括号内是对 12 个目标成对重抽样 30,000 次得到的逐项 95% 区间。每个目标是一个统计单位，这些区间未校正多重比较。</p>{ct}
<h3>实际每个潜变量只测 32 次</h3><p>以测量得到的连续输出与干净目标对比，仍按 W₂ 评分。一次这样的连续输出需要 32 次电路制备与测量。</p>{table(d,"transfer","readout32_w2")}
<h3>如果用户关心的是单次测量输出的比特串</h3><p>按 128 个评估潜变量混合各自的比特串分布，计算 TV。8 比特双簇的优势保留下来，6 比特双簇没有复现。所有方法训练时都使用同一套连续特征；这里比较的是这些训练方式对比特串的附带效果。</p>{table(d,"transfer","bit_tv")}
<h2>有限测量会不会把方向估错</h2><p>对主实验中相同的 8 个种子、相同的真实和生成样本，在第 1、40、80 次更新分别将有限测量估出的方向与精确期望方向比较。余弦相似度为 1 表示完全同向，0 表示垂直。主设置的漂移向量平均为 {align.loc["main","field_cos"]:.2f}，最终电路参数更新前的梯度为 {align.loc["main","grad_cos"]:.2f}。每一步的测量增加至 4 倍后，两者变为 {align.loc["more","field_cos"]:.2f} 和 {align.loc["more","grad_cos"]:.2f}。更准的方向没有在所有任务上带来更低的最终误差。</p>
<p>下表比较相同 8 个种子下 Drifting 的最终 W₂。第二列保持总预算，将每步的潜变量数减半，每个潜变量的基础和移位测量翻倍。第三列保持 80 次更新，总训练预算增至 327,680。精确对照保留随机潜变量和小批量目标样本，消除了前向与梯度的量子测量抽样误差。各对照均沿用首轮有限测量下选择的超参数。</p>{control}
<h2>结论能说明什么</h2><p>原论文式机制在小型量子电路上能工作，对部分有多个簇的目标，排斥项值得保留。它未达到预设的跨规模投入门槛。若科研目标是普适、更省测量的生成器训练方法，目前证据支持暂缓扩大投入。若目标明确是多峰比特串生成，8 比特的 TV 结果支持将其保留为一个有针对性的候选。</p>
<p>本实验用无设备噪声的经典模拟器、固定的两种电路规模和能被电路表示的合成目标。电路以成对纠缠和最后一层跨对 CNOT 构造，可高效经典模拟。训练数据是预先给定的准确连续特征。若实际数据也来自未知量子态，估计目标特征还有额外成本。结果没有检验真实硬件、量子加速或不可同时测量的观测量。</p>
<p>所有阶段的预设规则、超参数、逐次训练记录、配对区间和梯度诊断在 <code>results</code>。在该目录的上一级用 Python 依次运行 <code>run.py</code>、<code>confirm.py</code>、<code>transfer.py</code>、<code>report.py</code> 即可复现。准备工作验证了两种规模的电路与独立稠密状态向量模拟一致、算法 2 与正负样本逐对求和一致、冻结目标和三个对照的梯度与数值差分一致。依赖 NumPy、SciPy、Numba、pandas 和 Matplotlib。</p></body></html>'''
    (ROOT/"report.html").write_text(report,encoding="utf8")
    print(f"Validated {len(d)//6} trials, {len(d)} checkpoints, {len(a)} alignment records; wrote report, plot and tables.")


if __name__=="__main__":
    main()
