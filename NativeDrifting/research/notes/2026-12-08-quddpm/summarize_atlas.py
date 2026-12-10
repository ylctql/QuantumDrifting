"""Compare the locked data-derived charts against matched controls."""
from pathlib import Path
import json
import sys
import numpy as np
from summarize import TASKS,paired
import matplotlib.pyplot as plt

def main(out):
    selection=json.loads((out/"atlas-selection.json").read_text())["selected"]
    summary={}
    for t in TASKS:
        rows=[json.loads((out/f"atlas-test-{t}-{s}.json").read_text())["scores"] for s in range(7101,7109)]
        config=selection[t]
        cfg=json.loads(config["register"])[1]
        match_key=json.dumps(["frozen",[cfg[0],0],0],separators=(",",":"))
        keys={**config,"same_frozen":match_key,**{m:m for m in ("original_register","QuDDPM","physics","neighbor","gaussian","replay","truth")}}
        by={m:np.array([r[k] for r in rows]) for m,k in keys.items()}
        summary[t]={"methods":{m:{"ot":float(a[:,0].mean()),"observable":float(a[:,1].mean())} for m,a in by.items()},
            "register_minus":{m:paired(by["register"][:,0],v[:,0]) for m,v in by.items()},
            "selected":config,"same_frozen":match_key}
    (out/"atlas-summary.json").write_text(json.dumps(summary,indent=2))
    fig,ax=plt.subplots(figsize=(9.3,4.1))
    yy=np.arange(len(TASKS))
    arms=(("original_register","Original register","#abb2bf","s"),("register","Chart + register","#243c99","o"),
          ("same_frozen","Same chart, frozen","#c87028","^"),("ot","Chart + OT","#368575","D"),("physics","Fitted physical family","#522949","P"))
    for i,(m,label,color,mark) in enumerate(arms):
        ax.scatter([summary[t]["methods"][m]["ot"] for t in TASKS],yy+(i-2)*.11,s=42,color=color,marker=mark,label=label)
    ax.set_xscale("log");ax.set_ylim(4.5,-.5)
    ax.set_yticks(yy,["1Q cluster","2Q cluster","2Q correlated noise","4Q Ising","1Q circle"])
    ax.set_xlabel("Held-out optimal transport cost (lower is better)")
    ax.grid(axis="x",alpha=.25);ax.spines[["top","right"]].set_visible(False)
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.18),ncol=3,frameon=False,fontsize=8)
    fig.tight_layout();fig.savefig(out/"atlas.png",dpi=180,bbox_inches="tight");plt.close(fig)

if __name__=="__main__":main(Path(sys.argv[1] if len(sys.argv)>1 else "results"))

