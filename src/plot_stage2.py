# Written by Claude Opus 5.5 (claude-opus-5-5). User prompt: "see logs and tell me what is done what is mising and write
# script that append results in summary.md and copy results in report with some plots"
# (+ "confusion matrix is redundunt ... keep only the best", "Instead of writing all seed in table add mean +- std")
#
# python -m src.plot_stage2  -> experiments/figures/{stage2_table.tex, stage2_k_sweep.pdf, stage2_confusion.pdf,
#                                                   stage2_head_weights.pdf}
# Reads the finished Stage-2 runs (val split); the report \input's the table and \includegraphics the figures.
# Table: mean +- std over seeds. Confusion: best paper-architecture run vs best new-architecture run (by val MF1).
# Head weights = paper Fig. 7 style: L2 norm of the FC(300k -> 5) weights per class and per neighbouring epoch.
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

from src.constants import CLASS_NAMES
from src.results import Results

EXP, S2, OUT = Path("experiments"), Path("experiments/stage_2"), Path("experiments/figures")
SWEEP = S2 / "00-frozen-k-sweep/seed_42"
BEST_K = json.loads((SWEEP / "best_k.json").read_text())["k"]
STAGE1_NAME = r"Stage 1 only (paper model)"
OURS = r"Stage 1 only (attention pooling 128-d)"
ROWS = {  # report name -> run dirs (one per seed), in report order
    STAGE1_NAME: [EXP / f"00-train-stage1-self-attn/seed_{s}" for s in (42, 0, 1710)],
    rf"Frozen, $k{{=}}{BEST_K}$ (best $k$ on val)": [SWEEP / f"k_{BEST_K}"] + [S2 / f"03-frozen-seeds/seed_{s}/k_{BEST_K}" for s in (0, 1710)],
    r"Frozen, $k{=}15$ (paper EDF-78)": [SWEEP / "k_15"],
    rf"Fine-tuned Stage 1, $k{{=}}{BEST_K}$": [S2 / "02-finetune/seed_42"],
    r"Frozen time branch only, $k{=}15$": [S2 / "01-frozen-branches/time-only/seed_42/k_15"],
    r"Frozen frequency branch only, $k{=}15$": [S2 / "01-frozen-branches/freq-only/seed_42/k_15"],
    r"Frozen, zero padding, $k{=}15$": [S2 / "04-frozen-padding/zeros/seed_42/k_15"],
    r"Frozen, skip edges, $k{=}15$": [S2 / "04-frozen-padding/skip/seed_42/k_15"],
    r"Frozen multi-head attention, $k{=}15$": [S2 / "05-frozen-mha/seed_42/k_15"],
    r"Frozen per-night z-score, $k{=}15$": [S2 / "06-frozen-z-score-night/seed_42/k_15"],
    OURS: [EXP / f"06-pooling/attn-feat128/seed_{s}" for s in (42, 0, 1710)],
    rf"Frozen attention pooling 128-d, $k{{=}}{BEST_K}$": [S2 / f"07-frozen-attn-pool-128/seed_{s}/k_{BEST_K}" for s in (42, 0, 1710)],
    rf"Fine-tuned attention pooling 128-d, $k{{=}}{BEST_K}$": [S2 / "08-finetune-attn-pool-128/seed_42"],
}
NEW_ARCH = list(ROWS)[list(ROWS).index(OURS):]  # below the separator, params in bold
results = Results.aggregate(ROWS)
OUT.mkdir(parents=True, exist_ok=True)
plain = lambda name: name.replace("$", "").replace("{=}", "=")

# ---------- results table: mean +- std over seeds; Stage-1-only rows separated from Stage-2 rows ----------
(OUT / "stage2_table.tex").write_text(Results.latex(results, NEW_ARCH, separators=[list(ROWS)[1]]))

# ---------- k sweep (frozen, val) ----------
sweep = pd.read_csv(SWEEP / "k_sweep.csv")
fig, (left, right) = plt.subplots(1, 2, figsize=(8, 3))
for col, label in [("acc", "ACC"), ("mf1", "MF1"), ("kappa", r"$\kappa$")]:
    line, = left.plot(sweep["k"], sweep[col], "o-", ms=4, label=label)
    left.axhline(results[STAGE1_NAME]["mean"][col], ls="--", lw=0.8, color=line.get_color())
right.plot(sweep["k"], sweep["loss"], "o-", ms=4, color="k")
right.plot(BEST_K, sweep.set_index("k").loc[BEST_K, "loss"], "o", ms=9, mfc="none", color="r", label=f"best k = {BEST_K}")
left.set(xlabel="k (epochs)", ylabel="Validation score", title="dashed = Stage 1 only")
right.set(xlabel="k (epochs)", ylabel="Validation loss")
for ax in (left, right):
    ax.set_xticks(sweep["k"])
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "stage2_k_sweep.pdf")

# ---------- confusion matrices: best paper-architecture vs best new-architecture Stage-2 run (val MF1, seed 42) ----------
stage2_rows = [name for name in results if not name.startswith("Stage 1 only")]
shown = [max((n for n in stage2_rows if (n in NEW_ARCH) == new), key=lambda n: results[n]["mean"]["mf1"]) for new in (False, True)]
fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.1))
for ax, name in zip(axes, shown):
    preds = np.load(ROWS[name][0] / "val_preds.npz")
    cm = confusion_matrix(preds["y"], preds["logits"].argmax(1), labels=range(5), normalize="true")
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{100 * cm[i, j]:.0f}", ha="center", va="center", fontsize=8, color="white" if cm[i, j] > 0.5 else "black")
    ax.set(xticks=range(5), yticks=range(5), xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, xlabel="Predicted", ylabel="True")
    ax.set_title(f"{plain(name)} ({results[name]['params'] / 1e3:.0f}k)", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "stage2_confusion.pdf")

# ---------- head weights per class x neighbouring epoch (frozen heads) ----------
heads = sorted({BEST_K, 15, int(sweep["k"].max())})
fig, axes = plt.subplots(1, len(heads), figsize=(3.6 * len(heads), 2.6), gridspec_kw={"width_ratios": [k + 6 for k in heads]})
for ax, k in zip(axes, heads):
    weight = torch.load(SWEEP / f"k_{k}/head.pt", map_location="cpu", weights_only=False)["head"]["weight"]  # (5, 300k)
    norm = weight.reshape(5, k, -1).norm(dim=2).numpy()                                   # (5, k)
    image = ax.imshow(norm / norm.max(), cmap="viridis", aspect="auto", vmin=0, vmax=1)
    offsets = [i - k // 2 for i in range(k) if (i - k // 2) % (1 if k <= 5 else 5) == 0]
    ax.set(xticks=[o + k // 2 for o in offsets], xticklabels=offsets,
           yticks=range(5), yticklabels=CLASS_NAMES, xlabel="Epoch offset from centre", title=f"k = {k}")
fig.colorbar(image, ax=axes, fraction=0.02, label="||W|| / max")
fig.savefig(OUT / "stage2_head_weights.pdf", bbox_inches="tight")

print(f"{len(results)} rows -> {OUT}/", sorted(p.name for p in OUT.glob("stage2_*")))
