"""Paired contrasts for the pre-specified NATIVE-021 development study."""
from collections import defaultdict

import numpy as np
from scipy.stats import t
from shared_circuits import CELLS

TITLES = {"D-A":"输入变换", "S-D":"单分量限制", "H-S":"训练坐标、初值与顺序",
          "prefix-H":"缩短 H 训练", "R-prefix":"相同共有门更新序列后加 Y",
          "R-H":"相同读数上限加 Y", "R-A":"总差", "half":"缩短代价减总差一半"}
NAMES = {"bank":"固定 Ising","pauli":"相关 Pauli","phase":"连续相位",
         "control":"连续 Ising","mixed":"XX/ZZ 混合","exchange":"随机场 Heisenberg"}


def components(scores):
    a,d,s,h,r = (scores[k] for k in ("A","D","S","H","R"))
    out = {"D-A":d-a,"S-D":s-d,"H-S":h-s,"R-H":r-h,"R-A":r-a}
    if "prefix" in scores:
        short = scores["prefix"]
        out.update({"prefix-H":short-h, "R-prefix":r-short, "half":(short-h)-.5*(r-a)})
        if abs(sum(out[k] for k in list(TITLES)[:5])-(r-a)) > 1e-10:
            raise ValueError("Broken additive decomposition")
    return out


def aggregate(cells):
    roots = {CELLS[i][0] for i in cells}
    weights = {i:1/len(roots)/sum(CELLS[i][0]==CELLS[j][0] for j in cells) for i in cells}
    keys = sorted(set.intersection(*(set(r) for block in cells.values() for r in block)))
    result = {}
    for k in keys:
        vals = {i:np.array([r[k] for r in group]) for i,group in cells.items()}
        avg = float(sum(weights[i]*v.mean() for i,v in vals.items()))
        se = np.sqrt(sum(weights[i]**2*v.var(ddof=1)/len(v) for i,v in vals.items()))
        half = float(t.ppf(.975,3)*se)
        result[k] = dict(mean=avg,ci=[avg-half,avg+half],positive=int(sum((v>0).sum() for v in vals.values())))
    return result


def decision(suite, families, margin):
    if "half" not in suite or suite["R-A"]["mean"]<=0:
        return "不可判定"
    lo,hi = suite["half"]["ci"]
    count = sum(f["prefix-H"]["mean"]>0 for f in families.values())
    answer = ("支持优先追查更新次数" if lo>0 and count>=4 else
              "本路径不支持缩短训练解释过半" if hi<0 else "未决")
    if abs(suite["H-S"]["mean"])>margin:
        answer += "。训练坐标对照越过排查线，优先复核"
    return answer


def summarize(pairs, results, spec, sig):
    if len(pairs)!=40 or len(results)!=120:
        raise ValueError("All cells must finish")
    blocks = {}
    for bound in map(str,spec["caps"]):
        cells, details = defaultdict(list), {}
        for j in pairs:
            key = j["key"]
            meta = j["points"][bound]
            n = CELLS[j["seed"][1]][1]
            m,p = 6*n-2,8*n-2
            panels = {"A":meta["A"],"R":meta["R"]}
            row = {"paidA":meta["limit"],"paidR":meta["R_paid"],
                   "visitsA":meta["A_steps"]/m,"visitsR":meta["R_steps"]/p,
                   "commonR":meta["target"]/m}
            for a in spec["arms"]:
                run = results[key+"-"+a]
                pt = run["curve"][str(meta["limit"])]
                panels[a] = run["scores"][bound]["final"]
                row["paid"+a] = pt["paid"]["inverse"]
                row["visits"+a] = pt["updates"]/m
                row["init"+a] = float(np.mean(run["scores"][bound]["initial"]))
                if a in ("D","H"):
                    row["initA" if a=="D" else "initR"] = float(np.mean(run["scores"][bound]["anchor_initial"]))
                if a=="H" and str(meta["target"]) in run["prefixes"]:
                    short = run["prefixes"][str(meta["target"])]
                    panels["prefix"] = run["scores"][bound]["prefix"]
                    row["paidPrefix"] = short["paid"]["inverse"]
                    if short["updates"]!=meta["target"]:
                        raise ValueError("Prefix not aligned")
            for i in range(2):
                components({k:v[i] for k,v in panels.items()})
            row.update({k:float(np.mean(v)) for k,v in panels.items()})
            row.update(components(row))
            cells[j["seed"][1]].append(row)
            details[key] = row
        if set(cells)!=set(range(10)) or any(len(g)!=4 for g in cells.values()):
            raise ValueError("Incomplete teacher pairing")
        overall = aggregate(cells)
        families = {k:aggregate({c:v for c,v in cells.items() if CELLS[c][0]==k}) for k in NAMES}
        blocks[bound] = dict(suite=overall,families=families,teachers=details,
                   cells={str(c):aggregate({c:v}) for c,v in cells.items()},
                   missing=[k for k,r in details.items() if "prefix" not in r],
                   decision=decision(overall,families,spec["margin"]))
    bills = [r["executed"] for r in results.values()]
    costs = {k:sum(b[k] for b in bills) for k in ("teacher","student","inverse","student_cx","bell_cx",
                                                "encoding_gates","rejected")}
    costs.update(handles=np.sum([b["handles"] for b in bills],axis=0).tolist(),
                 max_replay=max(b["max_replay"] for b in bills),
                 known_teacher_cx=sum(b["teacher_cx"] or 0 for b in bills),
                 black_box_calls=sum(b["teacher"] for b in bills if b["teacher_cx"] is None),
                 tail=sum(r["executed"]["inverse"]-r["curve"][str(r["executed"]["inverse"])]["paid"]["inverse"]
                          for r in results.values()))
    if costs["inverse"]!=spec["reads"]:
        raise ValueError("Unexpected study cost")
    return dict(signature=sig,split="dev",costs=costs,budgets=blocks)


def markdown(data):
    text = ["# NATIVE-021 · 重复编码配对诊断","",
            "开发模拟。每项四位旧教师，每位一个训练种子。误差越低越好，差值为后者减前者。区间仅作描述。",
            "A 为 A4，D 为均匀三分量，S 为均匀单分量，H 沿用 R 的非 Y 门，短 H 与 R 共有门的更新顺序及次数一致。",
            "短 H 的读数另计。它衡量缩短 H 的代价，不能直接代表给 R 追加更新的收益。"]
    for cap,block in reversed(list(data["budgets"].items())):
        text.extend(["",f"## 总读数上限 {int(cap):,}","",block["decision"],
                     "",f"缺失前缀 {len(block['missing'])}/40。没有可用前缀的比较显示为 —。","",
                     "|六族等权分解|均值|描述性 95% 区间|","|---|---:|---:|"])
        for key,desc in TITLES.items():
            r = block["suite"].get(key)
            text.append(f"|{desc}|{r['mean']:+.5f}|[{r['ci'][0]:+.5f}, {r['ci'][1]:+.5f}]|"
                        if r else f"|{desc}|—|—|")
        for cols in (["A","D","S","H","prefix","R","R-A"], list(TITLES)[:5],
                     ["visitsA","visitsD","visitsS","visitsH","commonR","visitsR"],
                     ["paidA","paidD","paidS","paidH","paidPrefix","paidR"],
                     ["initA","initD","initS","initH","initR"]):
            text.extend(["","|组别|"+"|".join(cols)+"|","|---|"+"---:|"*len(cols)])
            sections = [("六族等权",block["suite"])]
            sections += [(NAMES[k],v) for k,v in block["families"].items()]
            sections += [(f"{NAMES[f]} {n} 比特",block["cells"][str(i)]) for i,(f,n) in enumerate(CELLS)]
            for label,a in sections:
                text.append("|"+label+"|"+"|".join(f"{a[k]['mean']:.5f}" if k in a else "—" for k in cols)+"|")
    b = data["costs"]
    text += ["","visits 表示每位置平均更新次数，commonR 仅计 R 的共有位置。paid 是入选完整更新的读数。init 是初始误差。",
             "",f"三臂新增 {b['inverse']:,} 次模拟读数，含尾批 {b['tail']:,} 次。教师正向 {b['teacher']:,} 次，学生正向 {b['student']:,} 次。完整资源账见 comparison.json。",""]
    return "\n".join(text)
