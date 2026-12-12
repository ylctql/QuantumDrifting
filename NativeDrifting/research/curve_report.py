"""Publish complete, paired checkpoints only. No interpolation of missing budgets."""
import csv
from io import StringIO
import os
from pathlib import Path
import tempfile

from curve_score import verdict
from curve_jobs import io


def atomic(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as fp:
        tmp = Path(fp.name)
        try:
            fp.write(data)
            fp.flush()
            os.fsync(fp.fileno())
        except BaseException:
            fp.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def status(folder, state, history, **info):
    atomic(folder/"status.json", io.canonical(dict(state=state, completed=[r["cap"] for r in history], **info)))


def export(folder, sig, spec, history, reason):
    summary = dict(signature=sig, status=reason, points=history,
                   prediction_met=verdict(history) if reason in ("plateau", "limit") else None)
    buf = StringIO()
    writer = csv.writer(buf)
    writer.writerow(["budget", "group", "name", "QDM", "OT", "QDM-OT", "paired_lower95", "paired_upper95"])
    for point in history:
        for group in ("suite", "capacity", "families", "cells"):
            items = {"all": point[group]} if group == "suite" else point[group]
            for key, rec in items.items():
                writer.writerow([point["cap"], group, key, *(rec[f] for f in ("qdm", "ot", "gap", "low", "high"))])
    atomic(folder/"summary.json", io.canonical(summary))
    atomic(folder/"curves.csv", buf.getvalue().encode("utf-8-sig"))
    charts(folder, spec, history, reason)


def charts(folder, spec, history, reason):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from io import BytesIO

    colors = dict(qdm="#00796B", ot="#C2531A")
    x = [p["cap"]/1024 for p in history]
    ticks = [v/1024 for v in spec["budgets"][::2] if v/1024 <= x[-1]]
    if x[-1] not in ticks and x[-1]/ticks[-1] > 1.3:
        ticks.append(x[-1])

    def axis(ax, small=False):
        ax.set_xscale("log", base=2)
        ax.set_xlim(min(x)/1.12, max(x)*1.12)
        step = 2 if small and len(ticks) > 4 else 1
        ax.set_xticks(ticks[::step], [f"{v:g}" for v in ticks[::step]])
        ax.minorticks_off()
        ax.grid(True, color="#DEE6EC", linewidth=.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#B4C0CD")
        ax.tick_params(labelsize=8 if small else 9, colors="#374B61", length=0, pad=5)

    def lines(ax, data, title, small=False):
        axis(ax, small)
        for r in colors:
            ax.plot(x, [d[r] for d in data], color=colors[r], label=r.upper(),
                    linewidth=1.9, marker="o", markersize=4)
        ax.set_title(title, fontsize=11, loc="left", color="#10263B", fontweight="bold")

    def save(fig, name):
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        atomic(folder/name, buf.getvalue())

    label = f"{len(history)} checkpoint{'s' if len(history) != 1 else ''}   /   {spec['teachers']} teachers per task   /   {reason}"
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    fig.subplots_adjust(left=.08, right=.98, bottom=.12, top=.85, hspace=.38, wspace=.22)
    fig.text(.08, .94, "Shared generator A    |    Equal total readouts", fontsize=17, color="#10263B", weight="bold")
    fig.text(.08, .90, label, fontsize=10, color="#50667C")
    rows = [p["suite"] for p in history]
    lines(axes[0, 0], rows, "Six-family mean error   /   lower is better")
    axes[0, 0].legend(frameon=False, fontsize=9)
    diff = axes[0, 1]
    axis(diff)
    diff.set_title("QDM minus OT   /   paired 95% intervals", fontsize=11, loc="left", color="#10263B", weight="bold")
    diff.axhline(0, color="#77899C", linestyle="--", linewidth=1)
    y = [r["gap"] for r in rows]
    err = [r["high"]-r["gap"] for r in rows]
    diff.errorbar(x, y, yerr=err, color="#5351A5", linewidth=1.7, marker="o", capsize=3, markersize=4)
    for ax, key in zip(axes[1], ("4", "8")):
        lines(ax, [p["capacity"][key] for p in history], f"K = {key}   /   mean error")
    fig.text(.5, .035, "Teacher + student training readouts  (x 1,024)    |    Descriptive intervals only", ha="center")
    save(fig, "curves.png")

    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    fig.subplots_adjust(left=.05, right=.99, bottom=.14, top=.83, hspace=.4, wspace=.35)
    fig.text(.05, .93, "Error by task    |    Lower is better", fontsize=16, weight="bold", color="#10263B")
    fig.text(.05, .88, label, fontsize=10, color="#50667C")
    for ax, key in zip(axes.flat, history[0]["cells"], strict=True):
        lines(ax, [p["cells"][key] for p in history], key.replace("-", "  ").capitalize(), True)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(.98,.98), ncol=2, frameon=False)
    fig.text(.5, .04, "Teacher + student training readouts  (x 1,024)    |    Each task has its own vertical scale", ha="center")
    save(fig, "tasks.png")
