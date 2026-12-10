"""Publish the final comparisons only after every formal test is present."""
import csv
import json
import os
from pathlib import Path
import numpy as np
from trials import METHODS,CASES,SIZES,TEST,DISCRETE,TRAIN_SHOTS

LABELS={"drift":"Drifting","mmd":"MMD","sinkhorn":"Sinkhorn","ratio":"直接概率比"}
NAMES={"round":"圆形单峰","thin":"细长单峰","parity":"偶校验","bars":"横竖条","digits":"手写数字 / 4 维 PCA"}
for case in CASES:
    if case.startswith("rare"):
        NAMES[case]=f"{case[4]} 峰 / 稀有峰 {int(case[-2:])}%"


def atomic_csv(path,rows):
    tmp=path.with_suffix(".tmp")
    names=list(dict.fromkeys(k for r in rows for k in r))
    with tmp.open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,names); w.writeheader(); w.writerows(rows)
    os.replace(tmp,path)


def make_report(path,results):
    rng=np.random.default_rng(2341)
    summary=[]; comparisons=[]; all_rows=[]; main_html=[]; detail_html=[]
    for case in CASES:
        for n in SIZES:
            scores={}
            for method in METHODS:
                runs=[results["test",case,n,method,s] for s in TEST]
                last=[r["records"][-1] for r in runs]
                assert all(row["shots"]==TRAIN_SHOTS for row in last)
                scores[method]=np.array([r["primary"] for r in last])
                threshold=.15 if case in DISCRETE else .085
                times=[next((x["shots"] for x in r["records"] if x["primary"]<=threshold),None) for r in runs]
                avg={k:float(np.mean([r[k] for r in last])) for k in last[0] if k not in ("shots","step")}
                summary.append(dict(case=case,n=n,method=method,seeds=len(TEST),measure="TV" if case in DISCRETE else "W2",
                                    **avg,threshold=threshold,reached=sum(t is not None for t in times),
                                    capped_mean_shots=np.mean([TRAIN_SHOTS if t is None else t for t in times])))
                for r in runs:
                    for x in r["records"]:
                        all_rows.append(dict(case=case,n=n,method=method,seed=r["job"][4],**x))
                detail=", ".join(f"{key}={val:.3f}" for key,val in avg.items() if key!="primary")
                detail_html.append(f"<tr><td>{NAMES[case]}</td><td>{n}</td><td>{LABELS[method]}</td><td>{detail}</td><td>{summary[-1]['reached']}/{len(TEST)}</td></tr>")
            idx=rng.integers(len(TEST),size=(12000,len(TEST)))
            for m in METHODS[1:]:
                delta=scores["drift"]-scores[m]
                low,high=np.quantile(delta[idx].mean(1),[.025,.975])
                comparisons.append(dict(case=case,n=n,baseline=m,drift_minus_baseline=delta.mean(),ci_low=low,ci_high=high))
            best=min(METHODS,key=lambda m:scores[m].mean())
            cells=[]
            for m in METHODS:
                x=f"{scores[m].mean():.4f}"
                cells.append(f"<td>{'<b>'+x+'</b>' if m==best else x}</td>")
            main_html.append(f"<tr><td>{NAMES[case]}</td><td>{n}</td><td>{'TV' if case in DISCRETE else 'W₂'}</td>{''.join(cells)}</tr>")
    atomic_csv(path/"summary.csv",summary); atomic_csv(path/"paired.csv",comparisons)
    atomic_csv(path/"curves.csv",all_rows)
    wins={m:sum(min(METHODS,key=lambda a:next(r['primary'] for r in summary if r['case']==c and r['n']==n and r['method']==a))==m for c in CASES for n in SIZES) for m in METHODS}
    ranking='，'.join(f'{LABELS[m]} {wins[m]} 项' for m in METHODS)
    groups={"稀有多峰":[c for c in CASES if c.startswith("rare")],"单峰":["round","thin"],"离散约束":["parity","bars"],"手写数字":["digits"]}
    score={(r['case'],r['n'],r['method']):r for r in summary}
    family_ranks=[]
    for group,cases in groups.items():
        ranks=[]
        for c in cases:
            for n in SIZES:
                values=np.array([score[c,n,m]["primary"] for m in METHODS])
                ranks.append([1+(values<v).sum()+.5*((values==v).sum()-1) for v in values])
        family_ranks.append(np.mean(ranks,axis=0))
    equal_rank="，".join(f"{LABELS[m]} {r:.2f}" for m,r in zip(METHODS,np.mean(family_ranks,axis=0)))
    outside=[np.mean([score[c,n,m]["off_mode"] for c in groups["稀有多峰"] for n in SIZES]) for m in METHODS]
    illegal=[score["parity",n,m]["invalid"] for n in SIZES for m in METHODS]
    diagnostics=f"四种方法的峰外样本比例均较高，各方法跨稀有多峰设置的均值介于 {min(outside):.1%} 与 {max(outside):.1%}。偶校验的非法比特串比例介于 {min(illegal):.1%} 与 {max(illegal):.1%}。这些任务应同时看绝对质量和名次。"
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>四类生成任务的等测量预算比较</title><style>body{{max-width:1050px;margin:40px auto;padding:0 16px;font:16px/1.7 "Microsoft YaHei",sans-serif;color:#253339}}table{{border-collapse:collapse;width:100%}}th,td{{border-bottom:1px solid #d6dfdf;text-align:left;padding:5px}}h2{{margin-top:28px}}</style>
<h1>四类生成任务的等预算比较</h1><p>每项为 12 个新种子的平均误差，越小越好。每个模型训练 81,920 次模拟量子测量。18 个“具体任务 × 比特数”组合中取得最低均值的次数为{ranking}。四种稀有多峰设置在这个计数中分别占一项；请结合各类任务和配对区间解释。</p>
<table><tr><th>任务</th><th>比特</th><th>指标</th><th>Drifting</th><th>MMD</th><th>Sinkhorn</th><th>直接概率比</th></tr>{''.join(main_html)}</table>
<h2>四类任务各占同等权重</h2><p>单项第一名记为 1。先在每类任务内平均各设置的名次，再让四类各占四分之一，得到{equal_rank}。名次越低越好，但不表示差距一定显著。{diagnostics}</p>
<h2>计算资源</h2><p>72 个完整试跑计入调参，随后从本地数据库续跑。设置和用时详见<a href="resource_estimate.json">并行实测估算</a>及<a href="execution.json">完整运行资源记录</a>。</p>
<h2>如何读这些结果</h2><p>连续数据用 256 个留出点和 256 个精确电路特征计算经验 W₂。额外用相同潜变量各测 32 次后重新打分。离散任务的 TV 使用 2,048 个标准正态潜变量平均得到的 Born 概率与精确目标分布比较。目标均独立于生成电路。数字的四维 PCA 和分类器均只在训练集拟合。两个规模使用相同的目标样本。实验在经典 CPU 上模拟，不含量子设备噪声。</p>
<p>四种方法共用八个旋转参数、可学习的潜变量角度编码器、数据和初始化。每个任务、规模、方法单独在三个调参种子上从六组设置中按最终验证误差挑选，再测试。单峰包含圆形高斯和轴向标准差比 6:1 的高斯。多峰簇权重和标签不会提供给生成器，距离中心超过三个簇内标准差的样本算作峰外。离散任务训练仅使用逐位特征，不提供奇偶性或条纹规则。</p>
<h2>任务专用指标</h2><p>covered 为恢复的模式比例。多峰以各目标模式权重的 25% 为恢复门槛，离散任务以合法模式理想概率的 10% 为门槛。off_mode、invalid 分别是峰外概率和非法比特串概率。tail_mass 是超出真实高斯 95% 椭圆的概率。class_mass_tv 为训练集分类器估计的数字类别占比误差，classifier_ref_accuracy 显示该分类器在留出数据上的准确率。</p>
<p>达标列统计第一次观测到 W₂ ≤ 0.085 或 TV ≤ 0.15 的次数。只在 0、10、20、40、60、80 步检查。CSV 另给未命中按预算上限计的平均训练测量数。</p>
<table><tr><th>任务</th><th>比特</th><th>方法</th><th>诊断</th><th>达标</th></tr>{''.join(detail_html)}</table>
<p>统计文件 <a href="paired.csv">paired.csv</a> 给出 Drifting 减各基线的配对差和逐项 95% bootstrap 区间。负数表示 Drifting 的误差更低。区间按训练种子重采样，不做多重比较校正。数字只对应一次固定的分层划分。查看 <a href="summary.csv">最终汇总</a> 与 <a href="curves.csv">各测量预算的原始分数</a>。</p></html>'''
    tmp=path/"report.tmp"; tmp.write_text(page,encoding="utf8"); os.replace(tmp,path/"report.html")
