"""NATIVE-070. One exact update of an unlabeled, variable-width ensemble."""
import itertools
import json
import sys
from collections import defaultdict

from branch_structure_control import I, PAULI, Z, branch, density, fidelity, frame, np, u

PI = np.pi
AXES = np.eye(3)
PAIRS = [(0, 1), (0, 2), (1, 2)]
PROBES = np.vstack([AXES, -AXES, [(AXES[i]+AXES[j])/np.sqrt(2) for i, j in PAIRS]])
PERMS = np.array(list(itertools.permutations(range(4))))
T_SIGNS = np.array([-1, -1, 1, 1])
TOL = 1e-10


def points(theta, r):
    p, q, h = theta
    w = np.arcsin(np.sqrt(h))
    return np.array([r*u(p) + a*np.sqrt(1-r*r)*branch(p, q+t*w)
                     for t in (-1, 1) for a in (-1, 1)])


def moment(xs):
    states = np.array([density(x) for x in xs])
    return np.einsum("iab,icd->acbd", states, states).reshape(4, 4)/len(xs)


def records(xs, rot):
    # The source and probes share a hidden rotation. A two-qubit register
    # exchange and a product of two pairwise signs are evaluated independently.
    probes = PROBES @ rot.T
    pair = np.mean(fidelity(xs, probes)**2, axis=0)
    target = moment(xs)
    joint = np.array([np.trace(moment([d]) @ target).real for d in probes])
    fresh = np.mean(fidelity(xs, probes), axis=0)**2
    return pair, joint, fresh


def decode(record):
    # 4 E[Y_d] - 1 = 2 d.mu + d^T M d, in program coordinates.
    b = 4*record-1
    mu = (b[:3]-b[3:6])/4
    cov = np.diag((b[:3]+b[3:6])/2)
    for k, (i, j) in enumerate(PAIRS):
        cov[i, j] = cov[j, i] = (b[6+k] - 2*PROBES[6+k] @ mu
                               - (cov[i, i]+cov[j, j])/2)
    one = np.einsum("k,kij->ij", mu, PAULI)
    two = np.einsum("ij,iab,jcd->acbd", cov, PAULI, PAULI).reshape(4, 4)
    target = (np.kron(I, I)+np.kron(I, one)+np.kron(one, I)+two)/4
    m = np.arctan2(mu[1], mu[0])
    basis = np.array([Z, u(m+PI/2)])
    shape = basis @ cov @ basis.T
    z = (shape[0, 0]-shape[1, 1]+2j*shape[0, 1])/np.trace(shape)
    direct = None if abs(z) < TOL else np.array([m, np.angle(z)/2, (1-min(1., abs(z)))/2])
    return target, direct


def shift_sets(theta):
    p, q, h = theta
    d = PI/4
    b = (1-np.sqrt(2))/2
    return [[(1, (p+d, q, h)), (-1, (p-d, q, h)),
             (b, (p+2*d, q, h)), (-b, (p-2*d, q, h))],
            [(1, (p, q+d, h)), (-1, (p, q-d, h))],
            [(2, (p, q, .5)), (-2, (p, q, 0.))]]


def fields(theta, r, gamma, fixed, target, rot=None):
    # rot is used only by the direct physical cycle simulation. The learner
    # receiving a nine-component record uses the unrotated program basis.
    def prepare(par):
        x = points(par, r)
        return moment(x if rot is None else x @ rot.T)
    s = prepare(theta)
    blocks = shift_sets(theta)
    queries = [sum(a*prepare(par) for a, par in group) for group in blocks]
    if rot is None:
        comm = s @ target - target @ s
        double = s @ comm - comm @ s
        extra = np.array([np.trace(x @ double).real for x in queries])
    else:
        # Linearity allows combining shift expectations before taking the trace.
        extra = np.array([2*(np.trace(x @ s @ s @ target).real
                             - np.trace(x @ s @ target @ s).real) for x in queries])
    base = 2*np.array([np.trace(x @ (target-s)).real for x in queries])
    if fixed:
        base[0] = extra[0] = 0.
    full = (base+2*gamma*extra)/(1+gamma*r*r)
    weighted = base.copy()
    weighted[1] *= 1+4*gamma*((1-r*r)/4)**2*(1-2*theta[2])**2/(1+gamma*r*r)
    return {"full": full, "remove": base, "weighted": weighted}


def pair_kernel(theta, r, target_xs, fixed):
    student = points(theta, r)
    def contrast(par):
        y = points(par, r)
        return np.mean(fidelity(y, target_xs)**2)-np.mean(fidelity(y, student)**2)
    grad = np.array([2*sum(a*contrast(par) for a, par in group)
                     for group in shift_sets(theta)])
    if fixed:
        grad[0] = 0.
    return grad


def assigned(xs, ys):
    return np.maximum(0, 1-fidelity(xs, ys))[np.arange(4), PERMS]


def ot_step(theta, r, direct, fixed, eta):
    p, q, h = theta
    student = points(theta, r)
    teacher = points(direct, r)
    losses = assigned(student, teacher).mean(axis=1)
    winner = PERMS[np.flatnonzero(losses <= losses.min()+1e-13)[0]]
    dq = np.cross(-u(p), student)
    deriv = np.array([np.cross(Z, student), dq, T_SIGNS[:, None]*dq])
    direction = np.einsum("kij,ij->k", deriv, teacher[winner])/8
    if fixed:
        direction[0] = 0.
    return step(theta, direction, eta, angular=True)


def step(theta, field, eta, angular=False):
    updated = theta + eta*field
    if angular:
        w = np.arcsin(np.sqrt(theta[2]))
        updated[2] = np.sin(np.clip(w+eta*field[2], 0, PI/4))**2
    else:
        updated[2] = np.clip(updated[2], 0, .5)
    return updated


def moves(theta, r, gamma, fixed, record, eta):
    target, direct = decode(record)
    grad = fields(theta, r, gamma, fixed, target)
    params = {name: step(theta, g, eta) for name, g in grad.items()}
    angular = grad["remove"].copy()
    angular[2] *= 2*np.sqrt(theta[2]*(1-theta[2]))
    params["raw_w"] = step(theta, angular, eta, angular=True)
    if direct is not None:
        if fixed:
            direct[0] = theta[0]
        params["direct"] = direct
        params["ot"] = ot_step(theta, r, direct, fixed, eta)
    return grad, params


def score(par, teacher, v, r, radius2):
    xs = points(par, r)
    costs = assigned(xs, teacher)
    loss = costs.mean(axis=1).min()
    cover = costs.max(axis=1).min() <= radius2+1e-14
    mean_dist = np.linalg.norm(xs.mean(axis=0)-teacher.mean(axis=0))/2
    return np.array([loss, float(cover), abs(np.arcsin(np.sqrt(par[2]))-v), mean_dist])


def summarize(rows):
    by_group = defaultdict(list)
    for row in rows:
        by_group[row["mode"]+"/"+row["subset"]].append(row)
        by_group[row["mode"]+"/all"].append(row)
    stats = {}
    for label, group in by_group.items():
        stats[label] = {}
        for name in group[0]["scores"]:
            a = np.array([entry["scores"][name] for entry in group])
            increase = a[:, 0]-np.array([entry["scores"]["start"][0] for entry in group])
            stats[label][name] = {
                "n": len(group), "L": a[:, 0].mean(), "cover": int(a[:, 1].sum()),
                "width_deg": float(np.rad2deg(a[:, 2]).mean()), "mean_D": a[:, 3].mean(),
                "up": int(np.sum(increase > TOL)), "worst_delta": float(max(increase)),
                "wrong_stops": sum(int(row["scores"]["start"][0] > TOL
                                       and row["changes"][name] < TOL) for row in group)}
    return stats


def run(spec):
    r, gamma, eta = (spec[k] for k in ("r", "gamma", "rate"))
    m, beta = np.deg2rad([spec["teacher_mean_deg"], spec["teacher_axis_deg"]])
    keys = ["teacher_width_deg", "student_width_deg", "axis_error_deg", "mean_offset_deg"]
    errors = defaultdict(float)
    peaks = defaultdict(float)
    counts = defaultdict(int)
    rows = []

    def check(tag, a, b):
        e = float(np.max(np.abs(a-b)))
        if not np.isfinite(e):
            raise ValueError(tag)
        errors[tag] = max(errors[tag], e)

    for vd, wd, delta, offset in itertools.product(*(spec[k] for k in keys)):
        v, w, err, off = np.deg2rad([vd, wd, delta, offset])
        fixed = offset == 0
        mode = "fixed" if fixed else "joint"
        theta = np.array([m+off, beta-err, np.sin(w)**2])
        teacher = points((m, beta, np.sin(v)**2), r)
        student = points(theta, r)
        radius2 = np.min((1-fidelity(teacher, teacher))[np.triu_indices(4, 1)]) * (
            spec["coverage_radius_fraction"]**2)
        start = score(theta, teacher, v, r, radius2)
        kernel = pair_kernel(theta, r, teacher, fixed)
        reference = None
        for angle in spec["frame_rad"]:
            rot = frame(angle)
            xs = teacher @ rot.T
            pair, joint, fresh = records(xs, rot)
            counts["cells"] += 1
            check("same_event", pair, joint)
            check("fresh", fresh, ((1+PROBES @ (r*u(m)))/2)**2)
            check("tomography", decode(pair)[0], moment(teacher))
            if fixed:
                check("fresh_blind", fresh, np.mean(fidelity(student, PROBES), axis=0)**2)
                z = np.cos(2*v)*np.exp(2j*err)-np.cos(2*w)
                check("aligned_mmd", np.linalg.norm(moment(teacher)-moment(student))**2,
                      (1-r*r)**2*abs(z)**2/8)
            grad, params = moves(theta, r, gamma, fixed, pair, eta)
            second, other = moves(theta, r, gamma, fixed, joint, eta)
            cyclic = fields(theta, r, gamma, fixed, moment(xs), rot)
            check("kernel_with_self", grad["remove"], kernel)
            for name in grad:
                check("cycle_"+name, cyclic[name], grad[name])
                check("readout_"+name, second[name], grad[name])
            for name in params:
                check("write_"+name, params[name], other[name])
                if reference is not None:
                    check("frame_"+name, params[name], reference[name])
            effect = float(max(abs(grad["full"]-grad["remove"])))
            peaks["active_effect"] = max(peaks["active_effect"], effect)
            if wd == vd and delta == 0 and fixed:
                counts["matched"] += 1
                peaks["max_match_drift"] = max(peaks["max_match_drift"],
                                               float(max(abs(params["full"]-theta))))
            if vd == 45:
                shifted = points((m, beta+.37, .5), r)
                check("blind", moment(teacher), moment(shifted))
                if "direct" in params:
                    raise ValueError("Blind endpoint must abstain")
                reference = params
                continue
            counts["identifiable"] += 1
            scores = {name: score(par, teacher, v, r, radius2) for name, par in params.items()}
            peaks["max_direct_loss"] = max(peaks["max_direct_loss"], float(scores["direct"][0]))
            for label, a in [("field", grad), ("write", params)]:
                gap = float(max(abs(a["full"]-a["weighted"])))
                tag = mode+"_"+label+"_gap"
                peaks[tag] = max(peaks[tag], gap)
            if reference is None:
                subset = ("mixed" if wd != vd and abs(delta) in (15, 45) else
                          "spacing" if wd != vd and delta == 0 else
                          "orthogonal" if delta == 90 else
                          "aligned_shape" if delta == 0 else "direction")
                change = {k: float(max(abs(y-theta))) for k, y in params.items()}
                change["start"] = 0.
                scores["start"] = start
                clipped = not -1e-14 <= theta[2]+eta*grad["full"][2] <= .5+1e-14
                counts[mode+"_clipped"] += int(clipped)
                rows.append({"mode": mode, "subset": subset, "degrees": [vd, wd, delta, offset],
                             "scores": {k: y.tolist() for k, y in scores.items()},
                             "changes": change, "full_after": params["full"].tolist(),
                             "weighted_after": params["weighted"].tolist(), "clip": bool(clipped)})
            reference = params
    stats = summarize(rows)
    gates = {}
    for mode in ("fixed", "joint"):
        data = stats[mode+"/mixed"]
        a = data["full"]
        for name in ("remove", "weighted"):
            b = data[name]
            gates[mode+"_vs_"+name] = bool(a["L"] <= .95*b["L"] + TOL and
                  a["cover"] >= b["cover"] and a["width_deg"] <= b["width_deg"] + TOL)
    gates["pure_width"] = all(
        row["scores"]["full"][2] < row["scores"]["start"][2]-TOL for row in rows
        if row["mode"] == "fixed" and row["subset"] == "spacing")
    gates["distinct_fixed"] = min(peaks["fixed_field_gap"], peaks["fixed_write_gap"]) > TOL
    return {"metrics": {**counts, **peaks, "max_residual": max(errors.values())},
            "checks": errors, "gates": gates, "advance": all(gates.values()),
            "stats": stats, "score_keys": ["L", "covered", "width_rad", "mean_D"],
            "case_keys": ["v", "w", "beta_minus_q", "p_minus_m"], "rows": rows}


if __name__ == "__main__":
    print(json.dumps(run(json.load(sys.stdin)["settings"]), allow_nan=False))
