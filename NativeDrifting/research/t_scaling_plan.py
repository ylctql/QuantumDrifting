"""Exploratory design audit of NATIVE-026. No new training, no edits in runs/ or results/."""
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.special import ndtr
from scipy.stats import binom

from curve_progress import Progress
import scaling_analysis as fit

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/"runs/NATIVE-026/f9ec915fb34c1726"
OUT = ROOT/"figures"
NS = [2,3,4,5,6,7,8,10,12]
CANDIDATES = ("power","exp")
WINDOWS = (2,3,4)


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def read(name):
    return json.loads((RUN/name).read_bytes())


def audit():
    man,status,s,lock = [read(k+".json") for k in ("manifest","status","summary","prediction-lock")]
    signature = digest(man)
    assert status["stage"]=="verified" and signature==status["signature"] and signature.startswith(RUN.name)
    assert hashlib.sha256((RUN/"prediction-lock.json").read_bytes()).hexdigest()=="d5336c7be53582e1df0e008e6837aa9547ec47b60d90ce228d87687a7100be80"
    assert hashlib.sha256((RUN/"summary.json").read_bytes()).hexdigest()=="19da19ba844509f3bc26682661684e2f562a2659903aaf6d14ebc01e6f3bfbe1"
    spec=man["spec"]
    assert spec["fit"]+spec["predict"]==NS and spec["epsilon"]==.10 and spec["teachers"]==24
    assert spec["budgets"][16:21:2]==[2**23,2**24,2**25]
    rows={}
    with Progress("Read QDM paths",24*len(NS)) as bar:
        for n in NS:
            b=spec["units"][str(n)]
            receipts=[]
            for i in range(24):
                obj=read(f"n{n:02}-t{i:03}-qdm.json")
                body=obj["body"]
                assert digest(body)==obj["sha256"] and body["signature"]==signature and body["key"]==[n,i,"qdm"]
                assert [p["cap"] for p in body["state"]["path"]]==spec["budgets"]
                receipts.append(body["state"])
                bar.advance()
            arr=np.array([[[[panel[k] for k in ("A","B","C","T")] for panel in point["panels"]]
                           for point in r["path"]] for r in receipts])
            assert arr.shape==(24,21,2,4)
            a,w,c,t=arr.transpose(3,0,1,2)
            assert np.min(a)>0 and np.min(w)>=0 and np.all(a==a[:,0:1])
            np.testing.assert_allclose(t,(a+w-2*c)/b,atol=1e-13,rtol=0)
            np.testing.assert_allclose(t.mean(axis=(0,2)),s["sizes"][str(n)]["qdm"]["T"],atol=1e-13,rtol=0)
            bins=fit.bins([fit.hit(v,.10) for v in t],21)
            if n in spec["fit"]:
                assert bins.tolist()==lock["counts"][spec["fit"].index(n)]
            else:
                assert bins[-1]==24
            # The exact single-panel necessary condition uses both panels separately.
            necessary=(2*c>=a-.10*b).all(axis=2)
            assert not np.any((t<=.10).all(axis=2)&~necessary)
            change=lambda x:(x[:,20]-x[:,16]).mean(axis=1)
            db,dc=change(w)/b,-2*change(c)/b
            np.testing.assert_allclose(change(t),db+dc,atol=1e-12,rtol=0)
            rows[n]=dict(censored=int(bins[-1]),median_worker_seconds=float(np.median([r["seconds"] for r in receipts])),
                T_mean=t.mean(axis=(0,2)).tolist(),C_A_median=np.median((c/a).mean(axis=2),axis=0).tolist(),
                necessary_median=float(np.median(((a-.1*b)/(2*a)).mean(axis=2)[:,-1])),
                both_meet_necessary=necessary.sum(axis=0).tolist(), T_down=int((change(t)<0).sum()),
                C_down=int((change(c)<0).sum()),B_down=int((change(w)<0).sum()),
                B_term=float(db.mean()),C_term=float(dc.mean()))
    return signature,lock,rows


def probability(theta,kind,n,bits):
    u,s,log_sd=theta
    loc=u+s*(np.log2(n/2) if kind=="power" else n-2)
    return ndtr((np.asarray(bits)-loc)/math.exp(log_sd))


def forecasts(lock):
    params={}
    for lower in WINDOWS:
        counts=np.array(lock["counts"][lower-2:])
        sizes=list(range(lower,9))
        params[lower]={}
        for k in CANDIDATES:
            result=fit.fit(counts,sizes,np.log2(lock["budgets"]),k)
            assert result["valid"]
            if lower==2:
                np.testing.assert_allclose(result["theta"],lock["models"][k]["theta"],rtol=1e-6)
                result=lock["models"][k]
            params[lower][k]=result["theta"]
    table=[]
    for n,p in ((6,26),(7,26),(7,27),(8,27),(8,27.5),(8,28),(10,29),(10,30),(12,29)):
        rates={lo:{k:float(probability(par[k],k,n,p)) for k in CANDIDATES} for lo,par in params.items()}
        cond={}
        for k in CANDIDATES:
            old=probability(params[2][k],k,n,25)
            cond[k]=float((rates[2][k]-old)/(1-old))
        table.append(dict(n=n,log2_budget=p,cap=round(2**p),new_teacher=rates,conditional_on_no_hit_at_old_limit=cond))
    return params,table


def planning(rows,table):
    # Resuming a trajectory carries its incomplete final batch. No double-counting.
    work={}
    for n,p,total in ((6,26,16),(7,27,24),(8,27,24)):
        assert total==rows[n]["censored"]
        factor=2**(p-25)-1
        work[n]=dict(count=total,increment=total*factor*2**25,
            ideal_minutes=total*factor*rows[n]["median_worker_seconds"]/12/60)
    thresholds={}
    for m in (24,40,48,64,80,96):
        # Two possible directions at each of two fresh widths.
        hi=next(i for i in range(m//2+1,m+1) if binom.sf(i-1,m,.5)<=.05/4)
        thresholds[m]=dict(high=hi,low=m-hi,tail_at_half=float(binom.sf(hi-1,m,.5)),
            p_right_side_at_80=float(binom.sf(hi-1,m,.80)))
    for line in table:
        line["illustrative_m24"]={lo:{k:float(binom.sf(17,24,rates[k]) if k=="power" else
                                            binom.cdf(6,24,rates[k])) for k in CANDIDATES}
                                    for lo,rates in line["new_teacher"].items()}
    return work,thresholds

def draw(rows,params):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.ticker import PercentFormatter
    import matplotlib as mpl
    from matplotlib import font_manager
    font=Path(os.getenv("WINDIR","C:/Windows"))/"Fonts/msyh.ttc"
    if font.exists():
        font_manager.fontManager.addfont(font)
        mpl.rcParams["font.family"]=font_manager.FontProperties(fname=font).get_name()
    else:
        mpl.rcParams["font.family"]=["Noto Sans CJK SC","Microsoft YaHei","sans-serif"]
    mpl.rcParams["axes.unicode_minus"]=False
    navy,muted,green,orange,blue="#153449","#4C6371","#00786B","#B34A1B","#285CA3"
    fig=Figure(figsize=(13,6.4),dpi=155)
    canvas=FigureCanvasAgg(fig)
    fig.text(.048,.911,"区分增长规律前，先看训练有没有继续接近目标",fontsize=21,color=navy,weight="bold")
    fig.text(.048,.852,"左图来自 216 条 QDM 路径中的 6、7、8 比特组。右图用已有数据推算，尚未追加训练。",fontsize=12,color=muted)
    a,b=fig.subplots(1,2)
    fig.subplots_adjust(left=.08,right=.946,bottom=.245,top=.715,wspace=.277)
    for ax,title in zip((a,b),("实测  /  典型的跨组相似度 C/A","规划  /  8 比特新教师的累计达标率")):
        ax.set_title(title,loc="left",pad=16,fontsize=14,color=navy,weight="bold")
        ax.grid(axis="y",color="#D9E5EB",linewidth=.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=muted,labelsize=10,length=0,pad=7)
        ax.spines[:].set_visible(False)
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    x=np.arange(5)
    a.set_yscale("log")
    a.set_ylim(.0034,1.25)
    a.set_xlim(-.04,4.95)
    a.set_yticks([.005,.01,.03,.1,.4,1],["0.5%","1%","3%","10%","40%","100%"])
    a.minorticks_off()
    a.axhline(.40,color=muted,ls="--",lw=1.2)
    a.text(1.55,.294,"必要条件约 40%",color=muted,fontsize=10)
    for n,col in [(6,green),(7,blue),(8,orange)]:
        v=rows[n]["C_A_median"][16:]
        a.plot(x,v,color=col,marker="o",markersize=5,lw=2.5)
        a.text(4.1,v[-1],f"{n} 比特",va="center",color=col,fontsize=11,weight="bold")
    a.set_xticks([0,2,4],["839 万","1,678 万","3,355 万"])
    a.set_xlabel("每组累计读数（对数刻度）",labelpad=10,color=muted)
    z=np.linspace(25,29,100)
    b.set_ylim(0,1)
    b.set_xlim(25,29)
    b.axvline(27,color=muted,ls=":",lw=1.2)
    for k,col,name in [("power",blue,"幂律"),("exp",orange,"指数")]:
        ys=np.array([probability(params[lo][k],k,8,z) for lo in WINDOWS])
        b.fill_between(z,ys.min(0),ys.max(0),color=col,alpha=.115,lw=0)
        b.plot(z,ys[0],color=col,lw=2.6)
        v=probability(params[2][k],k,8,27)
        b.scatter([27],[v],s=50,color=col,zorder=5)
        b.text(26.89,v+.043,f"{name} {v:.1%}",color=col,ha="right",fontsize=11,weight="bold")
    b.set_xticks([25,26,27,28,29],["0.34 亿","0.67 亿","1.34 亿","2.68 亿","5.37 亿"])
    b.set_xlabel("每组累计读数（对数刻度）",labelpad=10,color=muted)
    fig.text(.048,.095,"各组先平均两份 C/A，再取 24 组中位数。纵轴为对数刻度。",color=muted,fontsize=10.3)
    fig.text(.048,.043,"虚线仅示意必要条件。正式达标仍用两份 T 连续两档 ≤ 0.10。",color=muted,fontsize=10.3)
    fig.text(.555,.095,"实线用 2 至 8 比特拟合。阴影显示从 2、3、4 比特起拟合",color=muted,fontsize=10.3)
    fig.text(.555,.043,"得到的预测范围。阴影只显示模型敏感性。",color=muted,fontsize=10.3)
    canvas.print_png(OUT/"qdm-scaling-plan.png")


def main():
    signature,lock,rows=audit()
    with Progress("Compare scenarios",3) as bar:
        params,table=forecasts(lock)
        bar.advance()
        work,thresholds=planning(rows,table)
        bar.advance()
        OUT.mkdir(exist_ok=True)
        draw(rows,params)
        obj=dict(signature=signature,description="Planning only. Changes compare 2^23 to 2^25. No training.",
                 diagnostics=rows,parameters=params,projections=table,continuations=work,binomial=thresholds)
        (OUT/"qdm-scaling-plan.json").write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf8")
        bar.advance()
    print("Verified 216 saved paths, including all score identities. Wrote planning chart and numbers.")


if __name__=="__main__":
    main()
