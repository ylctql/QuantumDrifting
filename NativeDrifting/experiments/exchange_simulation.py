"""NATIVE-051. Construct classical channels between physical measurement records."""
from nondestructive_exchange import (ST, SECOND, CROSS, DELTA, DIMS, I64, law, basis,
                                      deployment, distributions, sectors, phases, network,
                                      bell_table, json, sys, np, product)
from itertools import permutations


def evaluate(cfg):
    errors = []

    def check(a, b):
        errors.append(float(np.max(np.abs(np.asarray(a)-b))))

    def markov(mat):
        check(mat.sum(axis=1), 1.)
        check(min(0., mat.min()), 0.)

    ps, sym = sectors(check)
    probs = distributions(DELTA, ps, check)
    u, _ = network(phases()["seven"], sym, check)
    seven, count = bell_table(u, ps, check)
    markov(seven)
    check(seven @ np.eye(4)[count], np.array([[0, 1/32, 0, 31/32],
          [1/96, 0, 95/96, 0], [0, 1, 0, 0], [1, 0, 0, 0]]))
    labels = list(product(range(4), repeat=3))
    shuffle = np.zeros((64, 64))
    for i, triple in enumerate(labels):
        for perm in permutations(triple):
            shuffle[i, labels.index(perm)] += 1/6
    markov(shuffle)
    check(seven @ shuffle, seven)
    g7 = deployment(probs @ seven, check)["gain"]
    results = []
    for extra in cfg["extra"]:
        raw, rows = [], []
        sim0 = np.array(count == 3, float)
        if extra == 2:
            # Restore the missing J=0, k=1 mass. The three Cartesian triplet
            # colors are equal for a spin-zero pair of triplets.
            same = np.array([s.count(3) == 1 and len(set(s)) == 2 for s in labels], float)
            sim0 = (124*sim0+3*same/9)/127
        sim1 = (count == 2).astype(float)/9

        def resolved(column, spin):
            check(np.delete(column, spin), 0.)
            raw.append(column)
            rows.append(sim0 if spin == 0 else sim1)

        for bits in product([0, 1], repeat=3):
            k = I64
            for pair, bit in zip(CROSS, bits):
                k = ST[pair][bit] @ k
            n = sum(bits)
            if n >= 2:
                resolved(law(k, ps), 3-n)
                continue
            match = SECOND
            if n == 1:
                fixed = CROSS[bits.index(1)]
                (a, b), (c, d) = [e for e, flag in zip(CROSS, bits) if not flag]
                choices = [[(a, d), (c, b), fixed], [(a, b), (c, d), fixed]]
                for j in range(extra):
                    trip, sing = ST[choices[j][0]]
                    resolved(law(sing @ k, ps), 0)
                    k = trip @ k
                match = choices[extra % 2]
            read = basis(tuple(match)) @ k
            table = np.einsum("ya,jab,yb->yj", read, ps, read.conj(), optimize=True)/DIMS
            check(table.imag, 0.)
            for i, col in enumerate(table.real):
                if count[i] == n:
                    raw.append(col)
                    rows.append(shuffle[i])
                else:
                    resolved(col, 1-n)
        h = np.maximum(np.array(raw).T, 0.)
        fwd = np.array(rows)
        markov(h)
        markov(fwd)
        forward_error = np.max(np.abs(h @ fwd-seven))
        check(h @ fwd, seven)
        stats = deployment(probs @ h, check)
        out = dict(extra=extra, records=h.shape[1], active=int(sum(h.sum(axis=0)>1e-12)),
                   forward_error=forward_error, gain=stats["gain"])
        if extra == 1:
            # Reverse using the uniform public reference over the four J values.
            joint = h.mean(axis=0)[:, None]*fwd
            marginal = joint.sum(axis=0)
            rev = np.tile(h.mean(axis=0), (64, 1))
            use = marginal > 1e-13
            rev[use] = joint.T[use]/marginal[use, None]
            markov(rev)
            check(seven @ rev, h)
            check(stats["gain"], g7)
            out["reverse_error"] = np.max(np.abs(seven @ rev-h))
            joint_loss = 0.
            for col, r in zip(h.T, fwd):
                if col.sum() > 1e-12:
                    for y in np.flatnonzero(r):
                        joint_loss = max(joint_loss, np.max(abs(
                            col/col.sum()-seven[:, y]/seven[:, y].sum())))
            check(joint_loss, 0.)
            out["posterior_error"] = float(joint_loss)
        results.append(out)
    if not np.isfinite(errors).all():
        raise ValueError("nonfinite residual")
    return dict(metrics=dict(max_error=max(errors), strict_gap=results[-1]["gain"]-g7),
                checks=len(errors), seven_gain=g7, comparison=results)


if __name__ == "__main__":
    job = json.load(sys.stdin)
    if job["cell"]["id"] != "simulation":
        raise ValueError("unknown cell")
    print(json.dumps(evaluate(job["settings"]), allow_nan=False))
