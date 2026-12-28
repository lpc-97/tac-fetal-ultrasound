import os

os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MPLBACKEND="Agg")
import json
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import statistics as st

BASE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(
    description="Draw the frozen-detector, scale, FPN and structure results."
)
parser.add_argument("--out", type=Path, default=BASE / "generated")
D = parser.parse_args().out
D.mkdir(parents=True, exist_ok=True)


def read(name):
    return json.loads((BASE / (name + ".json")).read_text(encoding="utf8"))


runs = read("detectors")
controls = read("controls")["heart4cc_frcnn"]
diagnostics = read("diagnostics")


def metrics(row):
    return row["AP_by_seed"], row["AP50"]


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "font.size": 8.2,
        "axes.labelsize": 8.2,
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
        "axes.titlepad": 7,
        "axes.labelcolor": "#1C2F42",
        "axes.edgecolor": "#81909E",
        "axes.linewidth": 0.65,
        "xtick.color": "#223341",
        "ytick.color": "#223341",
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 3.5,
        "ytick.major.pad": 3,
        "xtick.labelsize": 8.1,
        "ytick.labelsize": 8.1,
        "text.color": "#1C2F42",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "legend.fontsize": 8.2,
        "axes.axisbelow": True,
        "grid.color": "#DCE3E9",
        "grid.linewidth": 0.55,
    }
)


def export(fig, k):
    fig.savefig(D / (k + ".pdf"))
    fig.savefig(D / (k + ".png"), dpi=180)
    plt.close(fig)


def label(ax, t):
    ax.set_title(t)


def ap(ax):
    ax.grid(axis="y")


def legend_kw():
    return dict(
        loc="lower center", borderaxespad=0, handletextpad=0.35, handlelength=1.2
    )


navy = "#2A5880"
red = "#C53B34"
gold = "#D19634"
grey = "#718194"
teal = "#43867B"
name = ["Source", "Fixed grid", r"T$^3$A", "WBF + re-scoring", "TAC-Lite", "TAC"]
marker = ["o", "P", "^", "s", "D", "*"]
colors = [grey, "#715C94", gold, navy, teal, red]
ms = [5.6, 6.8, 6.8, 5.8, 6, 10.6]
fig, axes = plt.subplots(1, 4, figsize=(7.25, 2.34))
fig.subplots_adjust(left=0.062, right=0.99, top=0.834, bottom=0.246, wspace=0.305)

for j, (key, ax) in enumerate(
    zip(["heart4cc_frcnn", "heart4cc_retinanet", "abdomen", "spine"], axes)
):
    X = runs[key]
    passes = X["T3A"]["passes"]
    points = [
        (0, 1, metrics(X["Source"])),
        (2, passes, metrics(X["T3A"])),
        (3, 18, metrics(X["WBF + re-scoring"])),
        (4, 3, metrics(X["TAC-Lite"])),
        (5, 7, metrics(X["TAC"])),
    ]
    if not j:
        points += [(1, n, metrics(controls["ss_fix%d_wbf_ar" % n])) for n in (3, 7)]
    for i, x, (vec, ap50) in points:
        y = st.mean(vec)
        ax.scatter(
            x,
            y,
            s=ms[i] ** 2,
            marker=marker[i],
            color=colors[i],
            edgecolor="white",
            linewidth=0.48,
            zorder=3,
        )
        if i == 5:
            ax.annotate(
                f"{y:.2f}",
                (x, y),
                xytext=(0, 6.7),
                textcoords="offset points",
                ha="center",
                color=red,
                fontsize=8.1,
                fontweight="bold",
            )
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 3, 7, 18])
    ax.set_xticklabels(["1", "3", "7", "18"])
    ax.set_xlim(0.76, 23)
    ax.minorticks_off()
    lo, hi, step = [(46, 57.6, 2), (41, 55.1, 3), (63.5, 71.85, 2), (54, 59.65, 1)][j]
    ax.set_ylim(lo, hi)
    ax.set_yticks(np.arange([46, 42, 64, 54][j], [57, 55, 71, 60][j], step))
    ap(ax)
    ax.text(
        0.5,
        1.116,
        ["(a) Heart-4CC", "(b) Heart-4CC", "(c) Abdomen", "(d) Spine"][j],
        fontsize=8.7,
        fontweight="bold",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
    )
    ax.text(
        0.5,
        1.022,
        ["Faster R-CNN", "RetinaNet", "Faster R-CNN", "Faster R-CNN"][j],
        fontsize=7.6,
        transform=ax.transAxes,
        ha="center",
        va="bottom",
    )
    ax.set_xlabel("Passes per frame")
axes[0].set_ylabel("AP")
h = [
    Line2D(
        [],
        [],
        marker=marker[i],
        color=colors[i],
        markersize=ms[i],
        markeredgewidth=0,
        linestyle="None",
        label=name[i],
    )
    for i in range(6)
]
fig.legend(
    handles=h, ncol=6, columnspacing=1.34, bbox_to_anchor=(0.52, -0.008), **legend_kw()
)
export(fig, "fig3_cost")
fig, axes = plt.subplots(
    1, 3, figsize=(7.25, 2.07), gridspec_kw={"width_ratios": [0.86, 1.36, 1]}
)
fig.subplots_adjust(left=0.115, right=0.989, top=0.856, bottom=0.261, wspace=0.265)
ax = axes[0]
for j, (suffix, lab, col, m) in enumerate(
    [("_1v", "One output", navy, "o"), ("", "Three fused", red, "D")]
):
    xx = []
    for k in ["fac_valscale", "fac_global", "tac", "fac_oracle"]:
        xx.append(diagnostics["scale"][k][j])
    ax.scatter(
        xx,
        [3, 2, 1, 0],
        s=32,
        marker=m,
        color=col,
        edgecolor="white",
        linewidth=0.48,
        label=lab,
    )
ax.set_yticks([3, 2, 1, 0])
ax.set_yticklabels(["Validation", "Stream", "ANI", "Labels"])
ax.set_xticks([49, 51, 53, 55])
ax.set_xlim(48.65, 55.35)
ax.set_ylim(-0.48, 3.48)
ax.grid(axis="x")
ax.set_xlabel("AP")
label(ax, "(a) Scale selection")
h1, l1 = ax.get_legend_handles_labels()
fig.legend(
    h1, l1, bbox_to_anchor=(0.166, 0.007), ncol=2, columnspacing=0.8, **legend_kw()
)
f = diagnostics["scale"]
for ax, t, groups, labs, title in [
    (
        axes[1],
        "shift",
        list(f["shift"]),
        ["≤1.25", "1.25–1.6", "1.6–2", ">2"],
        "(b) Scale change",
    ),
    (
        axes[2],
        "ndet",
        ["1-2", "3-5", ">5"],
        ["1–2", "3–5", ">5"],
        "(c) First-pass candidates",
    ),
]:
    x = np.arange(len(groups))
    w = 0.197
    for j, (k, lab, col) in enumerate(
        [
            ("source", "Source", "#9FACB9"),
            ("global3", "Stream median", navy),
            ("tac3", "TAC-Lite", red),
            ("oracle3", "Labels", gold),
        ]
    ):
        yy = [f[t][g][j] for g in groups]
        ax.bar(x + (j - 1.5) * w, yy, w * 0.94, label=lab, color=col)
    ax.set_xticks(x)
    ax.set_xticklabels(labs, fontsize=7.65)
    ax.set_yticks([0, 15, 30, 45, 60])
    ax.set_ylim(0, 63)
    ax.set_xlim(-0.52, len(groups) - 0.48)
    label(ax, title)
    ap(ax)
    ax.set_xlabel("Correction factor" if t == "shift" else "Number of boxes")
axes[1].set_ylabel("AP", labelpad=1.5)
h2, l2 = axes[-1].get_legend_handles_labels()
fig.legend(
    h2, l2, bbox_to_anchor=(0.666, 0.007), ncol=4, columnspacing=1.05, **legend_kw()
)
export(fig, "fig4_scale")

# Group annotated boxes by the FPN level assigned at each input scale.
fig, axes = plt.subplots(1, 6, figsize=(7.25, 1.99), sharey=True)
fig.subplots_adjust(left=0.075, right=0.993, bottom=0.265, top=0.847, wspace=0.16)
for j, (key, ax) in enumerate(
    zip(["c1-c2", "c1-c3", "c2-c1", "c2-c3", "c3-c1", "c3-c2"], axes)
):
    r = diagnostics["fpn"][key]
    assert all(row[-1] == 0 for row in r), "P5 is occupied. Include it in the plot."
    x = np.arange(3)
    for i, (lab, col) in enumerate(
        [
            ("Source training set", navy),
            ("Target at 800 px", "#ABBBCA"),
            ("Target after TAC-Refine", red),
        ]
    ):
        ax.bar(x + (i - 1) * 0.266, r[i][:3], width=0.252, label=lab, color=col)
    ax.set_xticks(x)
    ax.set_xticklabels(["P2", "P3", "P4"], fontsize=7.9)
    ax.set_ylim(0, 85)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_xlim(-0.53, 2.53)
    ap(ax)
    label(ax, key.replace("-", " → "))
axes[0].set_ylabel("Annotated boxes (%)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles,
    labels,
    bbox_to_anchor=(0.53, 0.007),
    ncol=3,
    columnspacing=1.5,
    **legend_kw(),
)
export(fig, "fig5_pyramid")

# Per-structure AP, using validation-selected T3A and the two-round variant.
fig, axes = plt.subplots(
    1, 3, figsize=(7.25, 2.64), sharey=True, gridspec_kw={"width_ratios": [9, 8, 6]}
)
fig.subplots_adjust(left=0.065, right=0.99, bottom=0.332, top=0.877, wspace=0.095)
for ax, ds, title in zip(
    axes, ["4c", "abdomen", "spine"], ["(a) Heart-4CC", "(b) Abdomen", "(c) Spine"]
):
    r = diagnostics["structures"][ds]
    x = np.arange(len(r))
    for j, (lab, col) in enumerate(
        [
            ("Source", "#A9B7C6"),
            (r"T$^3$A", gold),
            ("WBF + re-scoring", navy),
            ("TAC-Refine", red),
        ]
    ):
        ax.bar(
            x + (j - 1.5) * 0.202,
            [v[j] for v in r.values()],
            width=0.193,
            label=lab,
            color=col,
        )
    ax.set_ylim(0, 95)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_xticks(x)
    ax.set_xticklabels(
        list(r), rotation=36, ha="right", rotation_mode="anchor", fontsize=7.9
    )
    ax.set_xlim(-0.56, len(r) - 0.45)
    ap(ax)
    label(ax, title)
axes[0].set_ylabel("AP")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles,
    labels,
    bbox_to_anchor=(0.52, 0.012),
    ncol=4,
    columnspacing=1.5,
    **legend_kw(),
)
export(fig, "fig6_structures")
