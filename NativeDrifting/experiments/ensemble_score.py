"""Process ensemble scores for exact held-out simulator panels (NATIVE-025)."""
import numpy as np

METRICS = ("S", "R", "T")


def similarity(f):
    """Compute 1-sqrt(1-F) without cancellation at small F."""
    f = np.asarray(f, dtype=np.float64)
    if not np.all((0 <= f) & (f <= 1)):
        raise ValueError("Fidelity outside [0,1]")
    return f/(1+np.sqrt(1-f))


def within(k):
    if k.ndim != 2 or k.shape[0] != k.shape[1] or len(k) < 2:
        raise ValueError("Require a square score panel with at least two events")
    i, j = np.triu_indices(len(k), 1)
    return float((k[i,j]+k[j,i]).mean()/2)


def score(a, b, c, *, spread, baseline):
    """U-statistic numerator and three normalizations. No flooring or clipping."""
    if not np.isfinite([a,b,c,spread,baseline]).all() or min(spread, a+b, baseline) <= 0:
        raise ValueError("Unresolved score denominator")
    d = a+b-2*c
    return dict(A=a, B=b, C=c, D=d, S=d/spread, R=d/(a+b), T=d/baseline)


def from_fidelities(pp, qq, pq, *, spread, baseline):
    if np.shape(pq) != (len(pp), len(qq)):
        raise ValueError("Inconsistent cross panel")
    return score(within(similarity(pp)), within(similarity(qq)),
                 float(similarity(pq).mean()), spread=spread, baseline=baseline)


def calibrated_error(pp, qq, pq, baseline):
    """T alone. No 4,096-pair spread estimate or additional teacher required at test time."""
    if np.shape(pq) != (len(pp), len(qq)) or not np.isfinite(baseline) or baseline <= 0:
        raise ValueError("Invalid reference or panel")
    return (within(similarity(pp))+within(similarity(qq))-2*float(similarity(pq).mean()))/baseline
