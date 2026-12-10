"""Post-screen measured-sign weight control; use only the original training records."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from ising_phase_screen import EQUAL, directory
from ising_phase_training import PARTICLES, STEPS, distribution, fitted_weights, prepare, score
from benchmark import save


def diagnostic(packet):
    n, h, seed, p = (packet[k] for k in ("n", "h", "seed", "p"))
    data, (down, truth, mix, _, _) = prepare(n, h, seed, p)
    train, start, _, magnetization = data
    sign = train.square() @ magnetization > 0
    freq = float(sign.double().mean())
    # Identify attenuation of the fitted kernel coefficient using exactly the same
    # pooled kernel/bandwidth as the formal weight arm (not separate bandwidths).
    from ising_phase_training import kernel
    scale = .5*(kernel(start,start,magnetization,False).mean() +
                kernel(start,train,magnetization,False).mean())
    kxx = kernel(start,start,magnetization,False,scale)
    kxy = kernel(start,train,magnetization,False,scale)
    half = PARTICLES//2
    wm = torch.tensor([0.]*half+[1/half]*half, dtype=start.dtype)
    delta = wm.flip((0,))-wm
    coordinates = (delta @ kxy - delta @ kxx @ wm) / (delta @ kxx @ delta)
    assert abs(float(coordinates.mean().clamp(0, 1))-packet["fitted_q"]) < 1e-9
    assert abs(fitted_weights(data)[1]-packet["fitted_q"]) < 1e-9
    target = distribution(truth, mix, down, n)
    assert np.allclose(packet["target_hist"], target[0])
    w = np.r_[np.full(half,freq/half),np.full(half,(1-freq)/half)]
    count = round(PARTICLES*freq)
    ids = np.r_[np.arange(count)%half,half+np.arange(PARTICLES-count)%half]
    return dict(n=n, h=h, p=p, seed=seed, stage=packet["stage"], observed_q=freq,
                fitted_q=packet["fitted_q"], kernel_positive=float(coordinates[sign].mean()),
                kernel_negative=float(coordinates[~sign].mean()),
                count_weight=score(start.numpy(),w,target,down,n),
                count_reassign=score(start.numpy()[ids],EQUAL,target,down,n))


def plot(folder, pairs):
    # Show all three record seeds for the pre-specified larger, held-out field.
    select = [(p, d) for p,d in pairs if p["stage"]=="test" and p["n"]==8 and p["h"]==.85]
    m = np.linspace(-1,1,9)
    fig, axes = plt.subplots(1,2,figsize=(10.5,4),layout="constrained")
    styles = [("target","Source","black","o"),("drift","Drifting","#b64d35","^"),
              ("drift_mag","Drifting + M","#e18c29","x"),("mmd_mag","MMD + M","#734990","D"),
              ("weight","Kernel weights","#0070a2","s"),("count_weight","Count weights","#2f8959","+")]
    for key,name,color,marker in styles:
        aligned = []
        for packet,extra in select:
            if key == "target":
                hist = packet["target_hist"]
            elif key == "count_weight":
                hist = extra[key]["hist"]
            else:
                hist = packet["results"][key][str(STEPS)]["hist"]
            aligned.append(np.array(hist)[::-1] if packet["p"]>.5 else np.array(hist))
        avg = np.mean(aligned, axis=0)
        axes[0].plot(m,avg,marker=marker,color=color,lw=1.35,label=name)
        mask = m > .25
        conditional = np.array([a[mask]/a[mask].sum() for a in aligned])
        axes[1].plot(m[mask],conditional.mean(0),marker=marker,color=color,lw=1.35)
    axes[0].set(xlabel="Magnetization (majority branch on right)",ylabel="Born probability",
                title="Peak mass",xticks=[-1,-.5,0,.5,1])
    axes[1].set(xlabel="Magnetization in the majority peak",ylabel="Conditional probability",
                title="Shape within the majority peak",xticks=[.5,.75,1])
    for ax in axes:
        ax.grid(axis="y",alpha=.2)
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle("Pinned Ising chain  |  8 spins, transverse field 0.85, three paired seeds")
    fig.savefig(folder/"peaks.png",dpi=160)
    plt.close(fig)


def main():
    folder,_ = directory()
    torch.set_num_threads(1)
    pairs = []
    with threadpool_limits(1):
        for name in ("test-*.json","balanced-*.json"):
            for file in sorted(folder.glob(name)):
                packet=json.loads(file.read_text(encoding="utf-8"))
                pairs.append((packet,diagnostic(packet)))
    assert len(pairs)==14
    save(folder/"weight-diagnostic.json",[d for _,d in pairs])
    plot(folder,pairs)
    for kind in ("test","balanced"):
        ds=[d for p,d in pairs if p["stage"]==kind]
        for key in ("count_weight","count_reassign"):
            print(kind,key,sum(d[key]["passed"] for d in ds),len(ds),
                  {m:round(float(np.mean([d[key][m] for d in ds])),5)
                   for m in ("branch_tv","peak_mass_tv","shape_tv","middle_error")})
        print("kernel coordinate means, positive and negative",
              [round(float(np.mean([d[k] for d in ds])),4) for k in ("kernel_positive","kernel_negative")])


if __name__=="__main__":
    main()
