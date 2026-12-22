# Written by Claude Opus 5.5 (claude-opus-5-5). User prompt: "copy the current results to the report under stage 1
# expierements ... the table under the stage 1 should repleace experiemnt with better name and if there are images of
# confusion matrix or weights of final layer like paper do it (dont write paragraphs just number and figures)"
# (+ "confusion matrix is redundunt ... keep only the best", "add paretor curve", "Instead of writing all seed in table add mean +- std",
# "instead of drawing point in each seed draw mean of points and like boxoutline for max and min",
# "not like actual box ... like the two outside lines")
#
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from src.plot_style import EDGE, FILL
from src.results import Results

EXP, OUT = Path("experiments"), Path("experiments/figures")
NAMES = {  # experiment folder -> report name, in report order (related rows together)
    "00-train-stage1-self-attn": r"Self-attention baseline ($m{=}3$)",
    "01-train-stage1-mha": r"Multi-head attention (4 heads)",
    "02-ablation-branches/time-only": r"Time branch only",
    "02-ablation-branches/freq-only": r"Frequency branch only",
    "03-m-blocks/m1": r"$m{=}1$ attention block",
    "03-m-blocks/m2": r"$m{=}2$ attention blocks",
    "04-z-score": r"Per-epoch z-score input",
    "05-z-score-night": r"Per-night z-score input",
    "06-pooling/mean": r"Mean pooling, 300-d",
    "06-pooling/attn": r"Attention pooling, 300-d",
    "06-pooling/attn-feat128": r"Attention pooling, 128-d",
    "07-width/w32-f64": r"Attention pooling, 64-d",
    "07-width/w16-f64": r"Attention pooling, 64-d, width 16",
    "07-width/w8-f64": r"Attention pooling, 64-d, width 8",
}
OURS = "06-pooling/attn-feat128"
NEW_ARCH = [NAMES[exp] for exp in NAMES if exp.startswith(("06-", "07-"))]  # below the separator, params in bold
seeds = {exp: sorted((EXP / exp).glob("seed_*/eval/report.json")) for exp in NAMES}
results = Results.aggregate({NAMES[exp]: [p.parent.parent for p in reports] for exp, reports in seeds.items()})
OUT.mkdir(parents=True, exist_ok=True)

# ---------- results table: mean +- std over seeds ----------
(OUT / "stage1_table.tex").write_text(Results.latex(results, NEW_ARCH))

# ---------- parameters vs macro-F1: point = mean, whiskers = min-max over seeds (same runs as the table) ----------
LABELS = {  # experiment -> (label, text offset in pt, horizontal alignment, sideways nudge in pt where models overlap)
    "00-train-stage1-self-attn": ("Baseline", (8, -12), "left", -5),
    "01-train-stage1-mha": ("4 heads", (8, 0), "left", 5),
    "02-ablation-branches/time-only": ("Time only", (0, -29), "center", 6),
    "02-ablation-branches/freq-only": ("Frequency only", (8, 0), "left", 0),
    "03-m-blocks/m1": ("1 block", (0, 8), "center", 0),
    "03-m-blocks/m2": ("2 blocks", (0, 8), "center", 0),
    "04-z-score": ("z-score per epoch", (8, 0), "left", 0),
    "05-z-score-night": ("z-score per night", (8, 0), "left", 0),
    "06-pooling/mean": ("300-d", (3, 26), "center", -7),
    "06-pooling/attn": ("", (0, 0), "center", 0),
    "06-pooling/attn-feat128": ("128-d (selected)", (-8, -14), "right", 0),
    "07-width/w32-f64": ("64-d", (-7, 0), "right", 0),
    "07-width/w16-f64": ("64-d, width 16", (0, 8), "center", 0),
    "07-width/w8-f64": ("64-d, width 8", (0, 8), "center", 0),
}
PT_PER_DECADE = 190  # width of one decade of the x axis at this figure size
color_of = lambda exp: "orange" if exp == "06-pooling/mean" else "green" if NAMES[exp] in NEW_ARCH else "blue"
fig, ax = plt.subplots(figsize=(7.3, 4), layout="constrained")
for exp, (label, offset, ha, nudge) in LABELS.items():
    if NAMES[exp] not in results:
        continue
    r, color = results[NAMES[exp]], color_of(exp)
    x, y = r["params"] / 1000 * 10 ** (nudge / PT_PER_DECADE), 100 * r["mean"]["mf1"]
    if r["n"] > 1:
        ax.errorbar(x, y, yerr=[[y - 100 * r["min"]["mf1"]], [100 * r["max"]["mf1"] - y]], color=EDGE[color], capsize=4, lw=1.2)
    ax.scatter(x, y, facecolor=FILL[color], edgecolor=EDGE[color], marker="*" if exp == OURS else "o", s=130 if exp == OURS else 32, zorder=3)
    ax.annotate(label, (x, y), xytext=offset, textcoords="offset points", fontsize=9, ha=ha, va="center",
                arrowprops=dict(arrowstyle="-", color="0.5", lw=.7) if label == "300-d" else None)
handles = [Line2D([], [], color=FILL[c], markeredgecolor=EDGE[c], marker="o", ls="", ms=6, label=label)
           for c, label in [("blue", "Flatten"), ("orange", "Mean pooling"), ("green", "Attention pooling")]]
handles.append(ax.errorbar([], [], yerr=[], color="0.3", capsize=4, lw=1.2, ls="", label="Min to max over seeds"))
ax.legend(handles=handles, loc="lower left", ncol=4, frameon=False, bbox_to_anchor=(0, 1), fontsize=9)
ax.set(xscale="log", xlabel="Parameters (thousands, log scale; overlapping models nudged sideways)", ylabel="Validation macro-F1 (%)",
       xlim=(12, 4000), ylim=(64, 78), xticks=[20, 60, 200, 600, 2000], xticklabels=["20", "60", "200", "600", "2,000"])
ax.minorticks_off()
ax.grid(axis="y")
fig.savefig(OUT / "pareto.pdf")
