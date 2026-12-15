"""Read-only arithmetic for the 2026-12-15 review. No training or score queries."""
import collections
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

NATIVE = Path(__file__).resolve().parents[2] / "NativeDrifting"
SCORES = NATIVE / "results/NATIVE-068"


def load(path):
    return json.loads((NATIVE/path).read_text(encoding="utf-8-sig"))


def rows(name):
    data = (SCORES/name).read_bytes()
    print(name, hashlib.sha256(data).hexdigest())
    return list(csv.DictReader(data.decode("utf-8-sig").splitlines()))


def close(a, b):
    np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)


def archive():
    entries = [load(f"research/ledger/{i:06}.json") for i in range(101,194)]
    print("Focus count (101-193)",len({x["focus"] for x in entries}),"records",len(entries))
    specs = [load(f"research/protocols/NATIVE-{i:03}.json") for i in range(38,69)]
    print("Protocol splits (038-068)",dict(collections.Counter(x["split"] for x in specs)))
    risk, rates = rows("risk.csv"), rows("rates.csv")
    for n in (15,30):
        def best(label):
            return min((x for x in risk if x["card"]=="67" and x["method"]==label
                        and x["kind"]=="attained" and int(x["n"])==n), key=lambda x:float(x["risk"]))
        g,j = best("group64"), best("full")
        base, score = float(g["risk"]),float(j["risk"])
        print(f"N={n}: group64={base:.12f}, full={score:.12f}, difference={base-score:.12f}, "
              f"relative drop={1-score/base:.6%}, bits={g['bits']}->{j['bits']}, "
              f"angles={g['angle_deg']},{j['angle_deg']}")
    def rate(label):
        return max(float(x["rate_per_round"]) for x in rates if x["method"]==label)
    print(f"Rate gain {rate('full')/rate('group64')-1:.6%}, "
          f"oracle ceiling over group64 {rate('known_frame')/rate('group64')-1:.6%}")


def geometry():
    # Work in the box frame. A common unitary leaves fidelities and SWAP probabilities invariant.
    sx,sy,sz = (np.array(p,complex) for p in (
        [[0,1],[1,0]], [[0,-1j],[1j,0]], [[1,0],[0,-1]]))
    def state(v):
        return (np.eye(2)+v[0]*sx+v[1]*sy+v[2]*sz)/2
    def metric(a,b):
        return np.einsum("aij,bji->ab",a,b).real
    def ot(a,b):
        f = metric(a,b)
        return 1-max(f.trace(), np.fliplr(f).trace())/2
    def mmd2(a,b,k):
        return (metric(a,a)**k).mean()+(metric(b,b)**k).mean()-2*(metric(a,b)**k).mean()
    r = .2
    def pair(m,beta):
        u = np.array([np.cos(m),np.sin(m),0])
        b = np.array([-np.sin(m)*np.sin(beta), np.cos(m)*np.sin(beta), np.cos(beta)])
        return np.array([state(r*u+s*np.sqrt(1-r*r)*b) for s in (-1,1)])
    p = pair(0,0)
    for h in np.deg2rad([24,-96,0,12,-12]):
        q = pair(h,0)
        close(ot(p,q),r*r*(1-np.cos(h))/2)
        close(mmd2(p,q,1),2*ot(p,q))
    print("OT and fidelity MMD^2 agree up to a factor of two on all five phases.")
    # Proposed control only. Vary the branch direction while keeping the mean identical.
    a,b = [pair(0,beta) for beta in (-np.pi/4,np.pi/4)]
    close(a.mean(0),b.mean(0))
    close(ot(a,b),.48)
    close(mmd2(a,b,1),0.)
    close(mmd2(a,b,2),.4608)
    print(f"Proposed pair: OT={ot(a,b):.6f}, MMD_F^2={mmd2(a,b,1):.6f}, "
          f"MMD_(F^2)^2={mmd2(a,b,2):.6f}")
    # SWAP sign on a teacher and a known box-frame probe has expectation F.
    probes = np.array([state([0,np.sin(t),np.cos(t)]) for t in (np.pi/4,-np.pi/4)])
    for source,sign in [(a,-1),(b,1)]:
        f = metric(source,probes)
        repeat = (f*f).mean(0)
        fresh = f.mean(0)**2
        close(repeat[0]-repeat[1],sign*.24)
        close(fresh[0]-fresh[1],0.)
        print(f"SWAP-product contrast with replay={repeat[0]-repeat[1]:.6f}, "
              f"without replay={fresh[0]-fresh[1]:.6f}")

    # Teacher angle beta, student angle q. A rotation of -q about X sends
    # Z to cos(q) Z + sin(q) Y in the m=0 frame.
    def moment(x):
        return sum(np.kron(rho,rho) for rho in x)/len(x)
    identity = np.eye(2)
    H = -(np.kron(sx,identity)+np.kron(identity,sx))/2
    s2 = 1-r*r
    count = 0
    for beta in np.linspace(-1.3,1.3,7):
        t = pair(0,beta)
        T = moment(t)
        for q in np.linspace(-np.pi/2,np.pi/2,9):
            z = pair(0,q)
            S = moment(z)
            close(ot(t,z),s2*(1-abs(np.cos(beta-q)))/2)
            close(mmd2(t,z,2),s2**2*np.sin(beta-q)**2/2)
            probes = np.array([state([0,np.sin(x),np.cos(x)])
                               for x in (q+np.pi/4,q-np.pi/4)])
            p = (metric(t,probes)**2).mean(0)
            negative_grad = s2**2*np.sin(2*(beta-q))/2
            close(2*s2*(p[0]-p[1]),negative_grad)
            close(-2j*np.trace(H@(S@T-T@S)),negative_grad)
            count += 1
    print(f"Proposed control: commutator, scaled SWAP contrast, and -grad MMD^2 agree for {count} pairs.")


if __name__=="__main__":
    archive()
    geometry()
