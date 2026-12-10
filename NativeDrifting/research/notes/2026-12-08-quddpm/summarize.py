"""Summarize paired holdout receipts and render a figure, without retraining."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TASKS=("cluster1","cluster2","noise","phase","circle")
NAMES=("register","drift","mmd","ot","neighbor","gaussian","replay","QuDDPM","QuDDPM_archive","QuDT","QuGAN","truth")
def paired(a,b):
    dif = np.asarray(a)-b
    rng = np.random.default_rng(845903)
    means = dif[rng.integers(len(dif),size=(20000,len(dif)))].mean(1)
    return {"delta":float(dif.mean()),"CI95":np.quantile(means,[.025,.975]).tolist(),
            "wins":int((dif<0).sum())}

def main(out):
    sel = json.loads((out/"selection.json").read_text())["selected"]
    result = {}
    for task in TASKS:
        rows = [json.loads((out/f"test-{task}-{s}.json").read_text()) for s in range(5101,5109)]
        controls = [json.loads((out/f"control-{task}-{s}.json").read_text()) for s in range(5101,5109)]
        by = {m:np.array([r["scores"][sel[task].get(m,m)] for r in rows]) for m in NAMES
              if sel[task].get(m,m) in rows[0]["scores"]}
        np.testing.assert_allclose(by["register"],[r["selected_register"] for r in controls],rtol=0,atol=1e-9)
        stats = {m:{"ot":float(a[:,0].mean()),"obs":float(a[:,1].mean()),
                    "obs_abs_error":float(abs(a[:,1]-a[:,2]).mean())} for m,a in by.items()}
        default = {m:np.array([r["default"][m][0] for r in controls]) for m in ("register","drift")}
        audit = [r["audit"] for r in controls]
        cost = [r["usage"][sel[task]["register"]]["expected_target_copies_per_teacher_so_far"] for r in rows]
        result[task] = {"methods":stats,"target_observable":float(by["register"][:,2].mean()),
            "register_minus":{m:paired(by["register"][:,0],v[:,0]) for m,v in by.items()},
            "tangent_minus":{m:paired(by["drift"][:,0],v[:,0]) for m,v in by.items()},
            "default_ot":{m:float(v.mean()) for m,v in default.items()},
            "tuned_minus_default":{m:paired(by[m][:,0],v) for m,v in default.items()},
            "accept":sum(a["accepted"] for a in audit)/sum(a["attempted"] for a in audit),
            "expected_accept":float(np.mean([a["pooled_expected_acceptance"] for a in audit])),
            "no_accept_queries":sum(a["no_accept_queries"] for a in audit),
            "projection_copies":sum(a["projection_copies"] for a in audit),
            "copies_final":float(np.mean([a["expected_two_anchors_per_query"] for a in audit])),
            "copies_train_avg":float(np.mean(cost)),
            "selected":sel[task]}
    (out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
    fig,axs=plt.subplots(1,2,figsize=(12,4.5),gridspec_kw={"width_ratios":[1.65,1]})
    colors=["#182e83","#4fa8a3","#ab6124","#a33a66","#526538","#40434e"]
    arms=[("register","Register drift"),("drift","Tangent drift"),("mmd","Kernel MMD"),
          ("ot","Batch OT"),("neighbor","Local interpolation"),("QuDDPM","QuDDPM")]
    yy=np.arange(5)
    for i,((m,title),color) in enumerate(zip(arms,colors)):
        vals=[result[t]["methods"][m]["ot"] for t in TASKS]
        axs[0].scatter(vals,yy+(i-2.5)*.085,label=title,c=color,s=32,marker=["o","v","D","^","P","s"][i])
    axs[0].set_xscale("log");axs[0].set_xlabel("Held-out optimal transport cost (lower is better)")
    axs[0].set_yticks(yy,["1Q cluster","2Q cluster","2Q correlated noise","4Q Ising","1Q circle"])
    axs[0].set_ylim(4.5,-.5);axs[0].grid(axis="x",alpha=.22)
    axs[0].legend(loc="upper center",bbox_to_anchor=(.5,-.18),ncol=3,frameon=False,fontsize=8)
    x=np.arange(5)
    for offset,(m,label) in enumerate(arms[:2]):
        ratio=[result[t]["methods"][m]["ot"]/result[t]["default_ot"][m] for t in TASKS]
        axs[1].bar(x+(offset-.5)*.34,ratio,width=.34,color=colors[offset],label=label)
    axs[1].axhline(1,color="black",linewidth=1,linestyle="--")
    axs[1].set_ylabel("Tuned cost / default cost");axs[1].set_xticks(x,["1Q cl.","2Q cl.","Noise","Ising","Circle"])
    axs[1].set_ylim(bottom=0);axs[1].grid(axis="y",alpha=.2);axs[1].legend(loc="upper center",bbox_to_anchor=(.5,-.18),ncol=2,frameon=False,fontsize=8)
    for ax in axs: ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out/"benchmark.png",dpi=180,bbox_inches="tight")
    plt.close(fig)

if __name__=="__main__": main(Path(sys.argv[1] if len(sys.argv)>1 else "results"))

