"""Recreate the exploratory comparisons in mechanism.md, using cached CSV data."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

folder = Path(__file__).resolve().parent
a, b, grid = [pd.read_csv(folder/f) for f in ("components.csv","matching.csv","grid.csv")]
assert (len(a),len(b),len(grid))==(2560,1280,15360)
assert a.max_abs_error.max() < 1e-8
keys = ["rule","cap","cell","teacher_id","k","replica"]
assert not a.duplicated(keys).any() and not b.duplicated(keys).any()
early, late = 262144, 2097152
for f in (a,b,grid):
    f["family"]=f.task.str.split("-").str[0]
block = ["family","task","teacher_id"]
metrics = ["S","cross","teacher","student","ratio","proxy","rms"]
raw = a.merge(b[keys+["S","lr","proxy","rms"]],on=keys,validate="1:1",suffixes=("","_ref"))
assert len(raw)==1280 and (raw.S-raw.S_ref).abs().max() < 1e-8
raw["twice_cross"] = 2*raw.cross
raw["minus_student"] = -raw.student
metrics += ["twice_cross","minus_student"]
per_teacher=raw.groupby(block+["cap","rule"])[metrics].mean()
group=per_teacher.unstack("rule")
results=[]


def summarize(name, frame):
    by_task=frame.groupby(level=[0,1])
    assert (by_task.size()==8).all()
    means=by_task.mean()
    count=means.groupby(level=0).size()
    w=1/(6*count.reindex(means.index.get_level_values(0)).to_numpy())
    for metric in frame.columns:
        value=w@means[metric]
        half=t.ppf(.975,7)*np.sqrt(w**2@by_task.var()[metric]/8)
        results.append(dict(name=name,metric=metric,mean=value,lo=value-half,hi=value+half,
                            negative_teachers=int((frame[metric]<0).sum()),
                            negative_tasks=int((means[metric]<0).sum())))


q=group.xs("qdm",axis=1,level=1)
o=group.xs("ot",axis=1,level=1)
for name,sub in (("qdm",q),("ot",o),("qdm-ot",q-o)):
    first, final = [sub.xs(k,level="cap") for k in (early,late)]
    summarize(name+" early",first)
    summarize(name+" final",final)
    summarize(name+" change",final-first)
out=pd.DataFrame(results)
out.to_csv(folder/"paired_diagnostics.csv",index=False)
print(out[out.metric.isin(["S","proxy","rms","twice_cross","minus_student"])].round(6).to_string(index=False))
print("Same LR, descriptive subset (three equally weighted tasks)")
same = raw[(raw.rule=="qdm") & (raw.lr==.15)].task.unique()
print(raw[raw.task.isin(same)].groupby(["rule","cap"]).S.mean().round(6))
print("Updates",raw.groupby(["rule","cap"]).updates.sum())
print("Task averages",raw[raw.cap==late].groupby(["task","rule"])[["S","proxy","ratio"]].mean().unstack().round(5))
ot=grid[(grid.rule=="ot") & (grid.cap_teacher==early)]
assert ot.used.nunique()==1 and ot.used.iloc[0]==262080
tab=ot.groupby(["task","k","candidate"]).S.mean().unstack()
print("Fixed .15 beats .03 in paired settings:",(tab.values[:,4:]<tab.values[:,:4]).sum(),"/ 80")
for condition, subset in (("all",ot),("locked batch/readout",ot[ot.chosen%4==ot.candidate%4])):
    means=subset.groupby(["lr","family","task"]).S.mean().groupby(level=[0,1]).mean().groupby(level=0).mean()
    print(condition,means)
print("Locked lr counts",raw[raw.cap==early].drop_duplicates(["rule","cell","k"]).groupby(["rule","lr"]).size())
