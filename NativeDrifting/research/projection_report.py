"""Paired development estimates and signed outputs for NATIVE-022."""
from collections import defaultdict

import numpy as np
from reupload_breakdown import aggregate, NAMES
from shared_circuits import CELLS

ARMS = "ADSHTIPU"
PATH = ["T-S","I-T","H-I"]
TESTS = ["P-H","P-A","H-A","P-D","P-U","U-H","H-S",*PATH]


def contrasts(values):
    diffs = {k:values[k[0]]-values[k[2]] for k in TESTS}
    for total,parts in [("H-S",PATH),("P-H",["P-U","U-H"])]:
        if abs(diffs[total]-sum(diffs[k] for k in parts))>1e-12:
            raise ValueError("Bad decomposition")
    return diffs


def decision(blocks, spec):
    low, high = [blocks[str(b)] for b in spec["caps"]]
    def mean(k, block=high):
        return block["suite"][k]["mean"]
    def groups(k):
        return [f[k]["mean"] for f in high["families"].values()]
    def screen(k):
        return (mean(k)<=spec["a_margin"] and
                sum(v<=spec["a_margin"] for v in groups(k))>=spec["families"] and
                max(groups(k))<=spec["worst"])
    improved = sum(v<0 for v in groups("P-H"))
    if (mean("P-H")<=-spec["margin"] and improved>=spec["families"] and
            mean("P-H",low)<=0 and screen("P-A")):
        verdict = "P 进入独立复核候选"
    elif mean("P-H")>=spec["margin"] or max(groups("P-A"))>spec["worst"]:
        verdict = "搁置这套固定投影"
    else:
        verdict = "保留 H，P 未决"
    lo,hi = high["suite"]["P-H"]["ci"]
    return dict(verdict=verdict,better_families=improved,includes_zero=lo<=0<=hi,
                passes_A={a:screen(a+"-A") for a in "PH"},
                offset={b:mean("P-U",v)*mean("U-H",v)<0 for b,v in blocks.items()},
                follow_up=[k for k in PATH if mean(k)*mean(k,low)>0 and
                           min(abs(mean(k)),abs(mean(k,low)))>=spec["margin"]])


def costs(results):
    bills = [r["executed"] for r in results]
    totals = {k:sum(b[k] for b in bills) for k in ("teacher","student","inverse","student_cx",
                                                  "bell_cx","encoding_gates","rejected")}
    totals.update(handles=np.sum([b["handles"] for b in bills],axis=0).tolist(),
                  max_replay=max(b["max_replay"] for b in bills),
                  known_teacher_cx=sum(b["teacher_cx"] or 0 for b in bills),
                  black_box_calls=sum(b["teacher"] for b in bills if b["teacher_cx"] is None),
                  tail=sum(r["executed"]["inverse"]-r["curve"][str(r["executed"]["inverse"])]["paid"]["inverse"]
                           for r in results))
    return totals


def summarize(pairs, results, archived, spec, sig):
    if len(pairs)!=40 or len(results)!=160 or len({p["key"] for p in pairs})!=40:
        raise ValueError("Incomplete study")
    blocks = {}
    for bound in map(str,spec["caps"]):
        details,cells = {},defaultdict(list)
        for job in pairs:
            key,cell = job["key"],job["seed"][1]
            limit = job["points"][bound]["limit"]
            row = {k:v for k,v in archived["budgets"][bound]["teachers"][key].items()
                   if k in {prefix+a for a in "ADSH" for prefix in ("","init","paid","visits")}}
            for a in spec["arms"]:
                r = results[key+"-"+a]
                point = r["curve"][str(limit)]
                row["paid"+a] = point["paid"]["inverse"]
                row["visits"+a] = point["updates"]/(6*CELLS[cell][1]-2)
                row[a] = float(np.mean(r["scores"][bound]["final"]))
                row["init"+a] = float(np.mean(r["scores"][bound]["initial"]))
            row.update(contrasts(row))
            if max(abs(row["init"+a]-row["init"+b]) for a,b in ("TS","IH"))>1e-10:
                raise ValueError("Matched physical initialization changed")
            details[key] = row
            cells[cell].append(row)
        if set(cells)!=set(range(10)) or any(len(g)!=4 for g in cells.values()):
            raise ValueError("Missing paired comparison")
        suite = aggregate(cells)
        for k in ("A","D","S","H","H-S"):
            if abs(suite[k]["mean"]-archived["budgets"][bound]["suite"][k]["mean"])>1e-12:
                raise ValueError("Inconsistent archived mean")
        blocks[bound] = dict(teachers=details,suite=suite,
            cells={str(c):aggregate({c:v}) for c,v in cells.items()},
            families={k:aggregate({c:v for c,v in cells.items() if CELLS[c][0]==k}) for k in NAMES})
    bill = costs(list(results.values()))
    if bill["inverse"]!=spec["reads"]:
        raise ValueError("Wrong total budget")
    return dict(signature=sig,split="dev",budgets=blocks,decision=decision(blocks,spec),costs=bill,
                by_arm={a:costs([r for k,r in results.items() if k.endswith("-"+a)]) for a in spec["arms"]})


def markdown(data):
    dec = data["decision"]
    lines = ["# NATIVE-022 · 固定投影与训练方式","",f"**{dec['verdict']}**。高档 P 相对 H 改善 {dec['better_families']}/6 族。"
             f"主差区间{'包含' if dec['includes_zero'] else '不含'}零。", "",
             "开发模拟，六族等权。误差越低越好，P−H 为 P 的误差减 H。四位旧教师每格各一个训练种子。区间仅用于描述。",
             "A 为原 A4，D 学习三路权重，S 和 H 为单轴。P 固定混合三路，U 再恢复均匀边缘。"
             "S→T→I→H 依次改变更新尺度、初值、位置顺序。U、T、I 只作诊断。", "",
             "通过相对 A 的初筛模型为 "+("、".join(a for a,v in dec["passes_A"].items() if v) or "无")+
             "。两档均值得复查的训练差为 "+("、".join(dec["follow_up"]) or "无")+"。"]
    for b,block in reversed(list(data["budgets"].items())):
        lines += ["",f"## 读数上限 {int(b):,}", "",
                  "P−U 与 U−H 方向相反，存在抵消。" if dec["offset"][b] else "投影两项未见异号抵消。","",
                  "|配对差|六族等权|描述性 95% 区间|差值为正的教师数|","|---|---:|---:|---:|"]
        for k in TESTS:
            v = block["suite"][k]
            lines.append(f"|{k}|{v['mean']:+.5f}|[{v['ci'][0]:+.5f}, {v['ci'][1]:+.5f}]|{v['positive']}/40|")
        groups = [("总体",block["suite"])]
        groups += [(NAMES[k],v) for k,v in block["families"].items()]
        groups += [(f"{NAMES[k]} {n} 比特",block["cells"][str(i)]) for i,(k,n) in enumerate(CELLS)]
        for cols in [list("ADHPUSTI"),TESTS]+[[p+a for a in ARMS] for p in ("init","visits","paid")]:
            lines += ["","|问题|"+"|".join(cols)+"|","|---|"+"---:|"*len(cols)]
            for label,grp in groups:
                lines.append("|"+label+"|"+"|".join(f"{grp[k]['mean']:.5f}" for k in cols)+"|")
    bill = data["costs"]
    lines += ["","init 为初始误差，visits 为每位置平均更新次数，paid 为入选完整批的读数。", "",
              f"新增 {bill['inverse']:,} 次有限测量模拟读数，含尾批 {bill['tail']:,} 次，拒绝 {bill['rejected']:,} 次。"
              f"教师正向 {bill['teacher']:,}、学生正向 {bill['student']:,}、学生逆 {bill['inverse']:,} 次。"
              "逐臂资源与逐教师差保存在 comparison.json。",""]
    return "\n".join(lines)
