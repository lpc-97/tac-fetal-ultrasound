"""Build the four quantitative figures from the same aggregates as the paper."""
import argparse
import json
import os
from pathlib import Path
import statistics as st

os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MPLBACKEND="Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import font_manager
import numpy as np

BASE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, default=BASE / "generated")
D = parser.parse_args().out
D.mkdir(parents=True, exist_ok=True)


def read(name):
    return json.loads((BASE / (name + ".json")).read_text(encoding="utf8"))


runs = read("detectors")
controls = read("controls")["heart4cc_frcnn"]
diagnostics = read("diagnostics")
fonts = {f.name for f in font_manager.fontManager.ttflist}
family = next(s for s in ("Times New Roman", "Liberation Serif", "STIXGeneral") if s in fonts)
ink, grey, light = "#212124", "#73777D", "#ACAFB1"
red, rose, navy, gold = "#B5232F", "#E49289", "#213E64", "#C58A23"
plt.rcParams.update({
    "font.family": family, "mathtext.fontset": "stix", "pdf.fonttype": 42,
    "font.size": 9.2, "axes.labelsize": 9.3, "axes.titlesize": 9.4,
    "axes.titlepad": 6, "axes.labelcolor": ink, "axes.edgecolor": ink,
    "axes.linewidth": .65, "xtick.color": ink, "ytick.color": ink,
    "xtick.major.size": 2.6, "ytick.major.size": 2.6, "xtick.major.width": .55,
    "ytick.major.width": .55, "xtick.major.pad": 3.4, "ytick.major.pad": 3.2,
    "xtick.labelsize": 8.8, "ytick.labelsize": 8.8, "text.color": ink,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "legend.fontsize": 9.15, "axes.axisbelow": True, "grid.color": "#DEDEE0",
    "grid.linewidth": .46, "axes.labelpad": 2.5, "axes.unicode_minus": False,
})


def export(fig, name):
    # The PDF carries the type and geometry. The bitmap is for viewing separately.
    fig.savefig(D / (name + ".pdf"))
    fig.savefig(D / (name + ".png"), dpi=400)
    plt.close(fig)


def guide(ax):
    ax.grid(axis="y", linestyle=(0, (2.2, 2.5)))


def key(fig, handles, n, center=.5, bottom=.006, spacing=1.4, **kw):
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(center, bottom),
               ncol=n, columnspacing=spacing, handlelength=1.15, handletextpad=.42,
               borderaxespad=0, borderpad=0, **kw)


def panel(ax, letter, label):
    ax.set_title(r"$\mathbf{(" + letter + r")}$  " + label, loc="left",
                 fontsize=8.65 if "R-CNN" in label or "RetinaNet" in label else 9.4)


def symbol(name, m, col, size, face=None):
    return Line2D([], [], marker=m, color=col, markersize=size, label=name,
                  linestyle="None", markerfacecolor=face or col, markeredgewidth=.85)


# Figure 3. Each seed is already averaged over the six directed transfers.
styles = [
    ("Source", "o", "#505154", 4.6, None),
    ("Fixed grid", "s", grey, 5.0, "white"),
    (r"T$^3$A", "h", gold, 5.9, None),
    ("WBF + re-scoring", "s", navy, 5.1, None),
    ("TAC-Lite", "D", red, 5.0, "#F6B4A7"),
    ("TAC", "*", red, 9.2, None),
]
settings = [
    ("heart4cc_frcnn", "Heart-4CC, Faster R-CNN", (46, 56.8), range(46, 57, 2)),
    ("heart4cc_retinanet", "Heart-4CC, RetinaNet", (41, 54.3), range(42, 55, 3)),
    ("abdomen", "Abdomen, Faster R-CNN", (63.5, 71.1), range(64, 71, 2)),
    ("spine", "Spine, Faster R-CNN", (54, 59.2), range(54, 60)),
]
fig, axes = plt.subplots(1, 4, figsize=(7.25, 2.43))
fig.subplots_adjust(left=.061, right=.989, bottom=.255, top=.862, wspace=.286)
for j, (ax, (ds, title, bounds, ticks)) in enumerate(zip(axes, settings)):
    r = runs[ds]
    data = [(0, 1, r["Source"]), (2, r["T3A"]["passes"], r["T3A"]),
            (3, 18, r["WBF + re-scoring"]), (4, 3, r["TAC-Lite"]), (5, 7, r["TAC"])]
    if ds == "heart4cc_frcnn":
        data.extend((1, k, controls[f"ss_fix{k}_wbf_ar"]) for k in (3, 7))
    for idx, count, row in data:
        _, shape, col, size, face = styles[idx]
        seeds = row["AP_by_seed"]
        assert len(seeds) == 3
        ax.errorbar(count, st.mean(seeds), yerr=st.pstdev(seeds), fmt=shape,
                    color=col, ms=size, mfc=face or col, mec=col, mew=.8,
                    capsize=2.9, elinewidth=.75, zorder=3, linestyle="none")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 3, 7, 18])
    ax.set_xticklabels(["1", "3", "7", "18"])
    ax.set_xlim(.78, 23)
    ax.minorticks_off()
    ax.set_ylim(*bounds)
    ax.set_yticks(list(ticks))
    guide(ax)
    panel(ax, "abcd"[j], title)
    ax.set_xlabel("Passes per frame")
axes[0].set_ylabel("Mean AP")
key(fig, [symbol(*item) for item in styles], 6, .52, .026, 1.75)
export(fig, "fig3_cost")

# Figure 4. Outlined and filled symbols distinguish single and fused outputs.
f = diagnostics["scale"]
fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.18),
                         gridspec_kw={"width_ratios": [1.12, 1.38, 1.04]})
fig.subplots_adjust(left=.06, right=.992, top=.857, bottom=.292, wspace=.296)
ax = axes[0]
for i, (k, color) in enumerate(zip(
        ("fac_valscale", "fac_global", "tac", "fac_oracle"), (grey, "#C97165", red, navy))):
    for idx, y in enumerate(f[k]):
        ax.plot(i, y, "o", mfc="white" if not idx else color, mec=color,
                markersize=5.35, mew=1.15, linestyle="none")
ax.set_xlim(-.48, 3.48)
ax.set_ylim(48.6, 55.2)
ax.set_yticks([49, 50, 51, 52, 53, 54, 55])
ax.set_xticks(range(4))
ax.set_xticklabels(["Fixed", "Stream", "ANI", "Labels"])
ax.set_xlabel("Scale estimate")
ax.set_ylabel("AP")
guide(ax)
panel(ax, "a", "Scale selection")
key(fig, [symbol("One output", "o", ink, 5, "white"), symbol("Three fused", "o", ink, 5)],
    2, .19, .025, .88)
for j, (field, labs, title, xlabel) in enumerate([
        ("shift", [r"$\leq$1.25", "1.25–1.6", "1.6–2", ">2"], "Scale change", "Correction factor"),
        ("ndet", ["1–2", "3–5", ">5"], "First-pass candidates", "Number of boxes")]):
    ax = axes[j+1]
    vals = np.array(list(f[field].values()))
    assert vals.shape == (len(labs), 4)
    x = np.arange(len(labs))
    for i, (lab, col) in enumerate(zip(
            ("Source", "Stream median", "TAC-Lite", "Labels"), (light, rose, red, navy))):
        ax.bar(x + (i-1.5)*.201, vals[:, i], width=.197, color=col, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels(labs, fontsize=8.45)
    ax.set_yticks([0, 15, 30, 45, 60])
    ax.set_ylim(0, 63)
    ax.set_xlim(-.52, len(labs)-.48)
    ax.set_xlabel(xlabel)
    panel(ax, "bc"[j], title)
    guide(ax)
axes[1].set_ylabel("AP", labelpad=1)
key(fig, axes[-1].get_legend_handles_labels()[0], 4, .674, .025, 1.28)
export(fig, "fig4_scale")

# Figure 5. Common y-axis and the same FPN levels for each direction.
fig, (axes, hist) = plt.subplots(2, 6, figsize=(7.25, 2.7), sharey="row",
                               gridspec_kw={"height_ratios": [1.2, 1]})
fig.subplots_adjust(left=.063, right=.993, bottom=.169, top=.797, hspace=.4, wspace=.16)
for j, (d, ax) in enumerate(zip(("c1-c2", "c1-c3", "c2-c1", "c2-c3", "c3-c1", "c3-c2"), axes)):
    r = diagnostics["fpn"][d]
    assert all(abs(sum(row)-100) < 1e-6 and row[-1] == 0 for row in r)
    x = np.arange(3)
    for i, (lab, col) in enumerate(zip(
            ("Source training set", "Target at 800 px", "Target after TAC-Refine"),
            (navy, light, red))):
        ax.bar(x + (i-1)*.26, r[i][:3], width=.255, color=col, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels(["P2", "P3", "P4"])
    ax.tick_params(axis="x", length=0)
    if j:
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    ax.set_ylim(0, 84)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_xlim(-.49, 2.49)
    guide(ax)
    ax.set_title(d.replace("-", r" $\rightarrow$ "), fontweight="bold")
    bottom = hist[j]
    percentages = diagnostics["scale_histogram"][d]
    assert len(percentages) == 32 and np.isclose(sum(percentages), 100)
    assert min(percentages) >= 0 and max(percentages) <= 25
    edges = np.linspace(-2, 2, len(percentages)+1)
    bottom.bar(edges[:-1], percentages, width=.121, align="edge",
               color=red, linewidth=0)
    bottom.axvline(0, linestyle=(0, (3, 2)), color=ink, lw=.65)
    bottom.set_xlim(-2, 2)
    bottom.set_xticks([-1, 0, 1])
    bottom.set_xticklabels(["0.5", "1", "2"])
    bottom.set_yticks([0, 10, 20])
    bottom.set_ylim(0, 25)
    guide(bottom)
    if j:
        bottom.spines["left"].set_visible(False)
        bottom.tick_params(axis="y", length=0)
axes[0].set_ylabel("Boxes (%)")
hist[0].set_ylabel("Frames (%)")
fig.text(.525, .012, r"Scale factor $f$ (log scale)", ha="center", fontsize=9.3)
key(fig, axes[-1].get_legend_handles_labels()[0], 3, .525, .929, 2)
export(fig, "fig5_pyramid")

# Figure 6. Absolute AP values, in the same class order as the dataset description.
fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.14), sharey=True,
                         gridspec_kw={"width_ratios": [9, 8, 6.4]})
fig.subplots_adjust(left=.056, right=.994, bottom=.303, top=.862, wspace=.1)
for j, (ax, ds, title) in enumerate(zip(
        axes, ("4c", "abdomen", "spine"), ("Heart-4CC", "Abdomen", "Spine"))):
    r = diagnostics["structures"][ds]
    x = np.arange(len(r))
    for i, (lab, col) in enumerate(zip(
            ("Source", r"T$^3$A", "WBF + re-scoring", "TAC-Refine"),
            (light, gold, navy, red))):
        ax.bar(x + (i-1.5)*.207, [v[i] for v in r.values()], width=.203,
               color=col, label=lab)
    ax.set_ylim(0, 96)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("Spinal end", "Spinal\nend") for s in r],
                       fontsize=8.08, linespacing=.95)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-.55, len(r)-.45)
    guide(ax)
    panel(ax, "abc"[j], f"{title} ({len(r)} structures)")
axes[0].set_ylabel("AP")
key(fig, axes[-1].get_legend_handles_labels()[0], 4, .515, .025, 2)
export(fig, "fig6_structures")
