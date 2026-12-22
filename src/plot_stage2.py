# Written by Claude Opus 5.5 (claude-opus-5-5). User prompt: "see logs and tell me what is done what is mising and write
# script that append results in summary.md and copy results in report with some plots"
# (+ "confusion matrix is redundunt ... keep only the best", "Instead of writing all seed in table add mean +- std",
# "can we draw fig like fig3 but for stage 2 experimints")
#
import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from src.plot_style import EDGE, FILL
from src.results import Results

EXP, S2, OUT = Path("experiments"), Path("experiments/stage_2"), Path("experiments/figures")
SWEEP = S2 / "00-frozen-k-sweep/seed_42"
BEST_K = json.loads((SWEEP / "best_k.json").read_text())["k"]
STAGE1_NAME = r"Stage 1 only (self-attention baseline)"
OURS = r"Stage 1 only (attention pooling 128-d)"
ROWS = {  # report name -> run dirs (one per seed), in report order
    STAGE1_NAME: [EXP / f"00-train-stage1-self-attn/seed_{s}" for s in (42, 0, 1710)],
    rf"Frozen, $k{{=}}{BEST_K}$ (best $k$ on val)": [SWEEP / f"k_{BEST_K}"] + [S2 / f"03-frozen-seeds/seed_{s}/k_{BEST_K}" for s in (0, 1710)],
    r"Frozen, $k{=}15$ (reference setting)": [SWEEP / "k_15"],
    rf"Fine-tuned Stage 1, $k{{=}}{BEST_K}$": [S2 / "02-finetune/seed_42"],
    r"Frozen time branch only, $k{=}15$": [S2 / "01-frozen-branches/time-only/seed_42/k_15"],
    r"Frozen frequency branch only, $k{=}15$": [S2 / "01-frozen-branches/freq-only/seed_42/k_15"],
    r"Frozen, zero padding, $k{=}15$": [S2 / "04-frozen-padding/zeros/seed_42/k_15"],
    r"Frozen, skip edges, $k{=}15$": [S2 / "04-frozen-padding/skip/seed_42/k_15"],
    r"Frozen multi-head attention, $k{=}15$": [S2 / "05-frozen-mha/seed_42/k_15"],
    r"Frozen per-night z-score, $k{=}15$": [S2 / "06-frozen-z-score-night/seed_42/k_15"],
    OURS: [EXP / f"06-pooling/attn-feat128/seed_{s}" for s in (42, 0, 1710)],
    rf"Frozen attention pooling 128-d, $k{{=}}{BEST_K}$": [S2 / f"07-frozen-attn-pool-128/seed_{s}/k_{BEST_K}" for s in (42, 0, 1710)],
    rf"Fine-tuned attention pooling 128-d, $k{{=}}{BEST_K}$": [S2 / f"08-finetune-attn-pool-128/seed_{s}" for s in (42, 0, 1710)],
}
NEW_ARCH = list(ROWS)[list(ROWS).index(OURS):]  # below the separator, params in bold
results = Results.aggregate(ROWS)
OUT.mkdir(parents=True, exist_ok=True)

# ---------- results table: mean +- std over seeds; Stage-1-only rows separated from Stage-2 rows ----------
(OUT / "stage2_table.tex").write_text(Results.latex(results, NEW_ARCH, separators=[list(ROWS)[1]]))

# ---------- k sweep (frozen, val) ----------
sweep = pd.read_csv(SWEEP / "k_sweep.csv")
fig, ax = plt.subplots(figsize=(6.6, 2.6), layout="constrained")
ax.scatter(sweep["k"], sweep["loss"], facecolor=FILL["blue"], edgecolor=EDGE["blue"], s=46)
loss = sweep.set_index("k").loc[BEST_K, "loss"]
ax.scatter(BEST_K, loss, marker="*", s=180, facecolor=FILL["green"], edgecolor=EDGE["green"], zorder=3)
ax.annotate(f"Selected k = {BEST_K}", (BEST_K, loss), xytext=(6, 26), textcoords="offset points",
            arrowprops=dict(arrowstyle="-", color="0.5", lw=.7, shrinkB=7))
ax.set(xlabel="Consecutive EEG epochs (k)", ylabel="Validation loss", xticks=sweep["k"])
ax.grid(axis="y")
fig.savefig(OUT / "stage2_k_sweep.pdf")

# ---------- parameters vs macro-F1: point = mean, whiskers = min-max over seeds (same runs as the table) ----------
LABELS = [  # one per ROWS entry: (label, marker, text offset in pt, horizontal alignment, sideways nudge in pt where models overlap)
    ("Stage 1 only", "^", (-9, 0), "right", 0),
    ("Frozen", "o", (-9, -8), "right", -4),
    ("Frozen", "s", (9, -5), "left", 0),
    ("Fine-tuned", "o", (0, 11), "center", 5),
    ("Time only", "s", (0, 11), "center", 0),
    ("Frequency only", "s", (0, -12), "center", 0),
    ("Zero padding", "s", (-9, 0), "right", -10),
    ("Skip edges", "s", (9, 3), "left", 0),
    ("4 heads", "s", (9, 0), "left", 4),
    ("z-score per night", "s", (9, 0), "left", 0),
    ("Stage 1 only", "^", (9, 0), "left", 0),
    ("Frozen", "o", (-9, 0), "right", -5),
    ("Fine-tuned", "o", (9, 0), "left", 7),
]
PT_PER_DECADE = 840  # width of one decade of the x axis at this figure size
fig, ax = plt.subplots(figsize=(7.3, 3.3), layout="constrained")
for name, (label, marker, offset, ha, nudge) in zip(ROWS, LABELS, strict=True):
    r, color = results[name], "green" if name in NEW_ARCH else "blue"
    x, y = r["params"] / 1000 * 10 ** (nudge / PT_PER_DECADE), 100 * r["mean"]["mf1"]
    if r["n"] > 1:
        ax.errorbar(x, y, yerr=[[y - 100 * r["min"]["mf1"]], [100 * r["max"]["mf1"] - y]], color=EDGE[color], capsize=4, lw=1.2)
    ax.scatter(x, y, facecolor=FILL[color], edgecolor=EDGE[color], marker=marker, s=36, zorder=3)
    ax.annotate(label, (x, y), xytext=offset, textcoords="offset points", fontsize=9, ha=ha, va="center")
handles = [Line2D([], [], color=FILL[c], markeredgecolor=EDGE[c], marker="o", ls="", ms=6, label=label)
           for c, label in [("blue", "Baseline"), ("green", "Attention pooling 128-d")]]
handles += [Line2D([], [], color="white", markeredgecolor="0.3", marker=m, ls="", ms=6, label=label)
            for m, label in [("^", "No context"), ("o", f"k = {BEST_K}"), ("s", "k = 15")]]
handles.append(ax.errorbar([], [], yerr=[], color="0.3", capsize=4, lw=1.2, ls="", label="Min to max"))
ax.legend(handles=handles, loc="lower left", ncol=6, frameon=False, bbox_to_anchor=(-.02, 1), fontsize=9, columnspacing=1.2, handletextpad=.3)
ax.set(xscale="log", xlabel="Parameters (thousands, log scale; overlapping models nudged sideways)", ylabel="Validation macro-F1 (%)",
       xlim=(185, 620), ylim=(73, 82), xticks=[200, 250, 300, 400, 500], xticklabels=["200", "250", "300", "400", "500"])
ax.minorticks_off()
ax.grid(axis="y")
fig.savefig(OUT / "stage2_pareto.pdf")
