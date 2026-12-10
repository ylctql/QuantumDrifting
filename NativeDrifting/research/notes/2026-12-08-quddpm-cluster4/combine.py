"""Reconcile the earlier receipts, current runs and figure data into one six-row table."""
import hashlib
import json
import zipfile
import numpy as np
from common import ROOT,PRIOR,TEST,save
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def load(p):return json.loads(p.read_text(encoding="utf8"))
NAMES=("original_register","register","mmd","ot","frozen","QuDDPM","physics","truth")
HEADS=("原始漂移","局部漂移","局部 MMD","局部 OT","冻结局部模型","QuDDPM","物理族拟合","真实对真实")
LABELS={"cluster1":"1 比特聚类","cluster2":"2 比特聚类","cluster4":"4 比特聚类","noise":"2 比特相关噪声","phase":"4 比特 Ising 铁磁相","circle":"1 比特大圆"}
def old_rows():
    baseline=load(PRIOR/"results"/"atlas-summary.json")
    archive=load(PRIOR/"results"/"atlas_archive.json")
    result={}
    with zipfile.ZipFile(PRIOR/"receipts.zip") as z:
        for task,row in baseline.items():
            rs=[json.loads(z.read(f"results/atlas-test-{task}-{s}.json"))["scores"] for s in range(7101,7109)]
            result[task]={}
            for method in NAMES:
                if method=="QuDDPM":
                    val=np.mean([r[0] for r in archive[task][method]["rows"]])
                    expected=archive[task][method]["mean"][0]
                else:
                    key=row["selected"].get(method,method)
                    val=np.mean([r[key][0] for r in rs])
                    expected=row["methods"][method]["ot"]
                np.testing.assert_allclose(val,expected,rtol=0,atol=1e-12)
                result[task][method]=float(val)
    return result
def bootdiff(x,y,idx):
    d=np.asarray(x)-y
    return {"delta":float(d.mean()),"interval":np.quantile(d[idx].mean(1),[.025,.975]).tolist(),
            "wins":int((d<0).sum())}
def main():
    raw=ROOT/"raw"; lock=load(ROOT/"selection.json")["selected"]
    gen=[load(raw/f"gen-test-{s}.json")["scores"] for s in TEST]
    verify=load(ROOT/"distribution.json")
    center={m:np.array([row[lock.get(m,m)]["ot"] for row in gen]) for m in (*lock,"replay","neighbor","gaussian","physics","truth")}
    f0={m:np.mean([row[lock.get(m,m)]["F0"] for row in gen]) for m in center}
    center["center"]=np.array([1-row["target_F0"] for row in gen]);f0["center"]=1.
    qmethods={"QuDDPM":"diff-{}-20-100-120.json","QuDDPM_long":"diff-{}-20-100-360.json","QuDDPM_Adam":"adam-{}.json"}
    for name,pattern in qmethods.items():
        records=[load(raw/pattern.format(s))["scores"] for s in TEST]
        center[name]=np.array([r["ot"] for r in records]);f0[name]=np.mean([r["F0"] for r in records])
    idx=np.random.default_rng(8429).integers(8,size=(20000,8))
    rows=old_rows()
    rows["cluster4"]={k:float(center[k].mean()) for k in NAMES}
    checks={m:{"ot":float(a.mean()),"F0":float(f0[m]),"register_minus_method":bootdiff(center["register"],a,idx)} for m,a in center.items()}
    mmd={m:float(np.mean([v[m]["mmd2"] for v in verify.values()])) for m in next(iter(verify.values()))}
    lines=["| Table I 配置 | "+" | ".join(HEADS)+" |","|---|"+"---:|"*len(HEADS)]
    for t,label in LABELS.items():
        best = min(rows[t][m] for m in NAMES if m != "truth")
        vals = []
        for m in NAMES:
            value = f"{rows[t][m]:.6f}"
            if m != "truth" and rows[t][m] == best:
                value = f"**{value}**"
            if t == "cluster4" and m == "QuDDPM":
                value += "†"
            vals.append(value)
        lines.append("| "+label+" | "+" | ".join(vals)+" |")
    table="\n".join(lines)
    intro = "# QuDDPM 表 I 六行统一比较\n\n指标为留出数据上每批 100 对 100 个量子态的等权经验最优匹配成本 1−F。每行有八个种子，每个种子四批；越低越好。真实对真实用于观察抽样尺度。粗体标出各任务中平均匹配成本最低的方法。\n\n"
    note = "\n\n† 四比特聚类 QuDDPM 为本地重建（每阶段最多 120 次 L-BFGS 迭代、解析平均测量分支）；其余五行为作者归档输出的统一重评分。四比特聚类宽度 ε=0.06 沿用作者双比特设定。物理族拟合使用任务族先验。配置来源、其他优化预算、独立分布指标和图 4 扫描见[验证报告](README.md)。\n"
    (ROOT/"six-rows.md").write_text(intro+table+note,encoding="utf8")
    sweeps={};fits={}
    fig,axs=plt.subplots(1,2,figsize=(9.4,3.8))
    for ax,(axis,grid) in zip(axs,[("T",(1,5,10,20)),("N",(10,30,100,200))],strict=True):
        sweeps[axis]={};fits[axis]={}
        for method,pattern,color in (("mean","diff-{}-{}-{}-120.json","#283b88"),("sampled","adamgap-{}-{}-{}.json","#a54b25")):
            g=[];summ=[]
            for k in grid:
                t,n=(k,100) if axis=="T" else (20,k)
                ds=[load(raw/pattern.format(s,t,n)) for s in TEST]
                values=np.array([d["gap"] for d in ds]);g.append(values)
                summ.append({"value":k,**{key:float(np.mean([d[key] for d in ds])) for key in ("train","valid","gap")},
                             "abs_gap":float(np.abs(values).mean()),"ci":np.quantile(values[idx].mean(1),[.025,.975]).tolist()})
            sweeps[axis][method]=summ
            g=np.array(g).T;means=g.mean(0);x=np.log(grid);xc=x-x.mean()
            boot=g[idx].mean(1);keep=(boot>0).all(1);slope=None;ci=None
            if (means>0).all():
                slope=float(np.log(means)@xc/(xc@xc))
                if keep.any():ci=np.quantile(np.log(boot[keep])@xc/(xc@xc),[.025,.975]).tolist()
            fits[axis][method]={"slope":slope,"ci_positive_resamples":ci,"positive_resamples":int(keep.sum())}
            ax.plot(grid,means,marker="o",color=color,label="Marginal / L-BFGS" if method=="mean" else "Sampled / Adam")
            ci=np.array([v["ci"] for v in summ])
            ax.fill_between(grid,ci[:,0],ci[:,1],color=color,alpha=.14)
        ax.axhline(0,color=".55",linewidth=.7);ax.set_xscale("log");ax.set_yscale("symlog",linthresh=.0005)
        ax.set_xlabel("Diffusion steps T (N = 100)" if axis=="T" else "Training states N (T = 20)")
        ax.set_xticks(grid,labels=[str(k) for k in grid]);ax.grid(alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
    axs[0].set_ylabel("Validation minus training MMD (Eq. 7)")
    axs[0].legend(frameon=False,fontsize=8);fig.tight_layout()
    fig.savefig(ROOT/"generalization.png",dpi=180);plt.close(fig)
    source_files=[PRIOR/"receipts.zip",PRIOR/"results"/"atlas-summary.json",PRIOR/"results"/"atlas_archive.json"]
    save(ROOT/"summary.json",{"rows":rows,"four_qubit":checks,"unbiased_MMD2":mmd,"target_F0":1-float(center["center"].mean()),
                              "sweeps":sweeps,"fits":fits,"prior_sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}})
    print("Six rows reconciled against all per-seed receipts.");print("fits:",fits)
if __name__=="__main__":main()

