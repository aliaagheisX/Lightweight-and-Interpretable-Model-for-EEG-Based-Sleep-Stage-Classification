# Written by GPT-6 (Codex). User prompt: "I think XAI plots can be better and understandblae"
# Colours edited by Claude Opus 5.6 (claude-opus-5-6). User prompt: "the last two figure are not same palette of our
# report as codex draw them make it same pallete",
# "can we make plots same style or same colors even",
# "can we add figure for Sanity check experiment",
# "add A but add best and random lines highlighted for comparison",
# "they have baselines of best of best and radnom of radnom like guidlines how to read"
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.constants import CLASS_NAMES
from src.plot_style import DIVERGING, EDGE, FILL

XAI = Path("experiments/xai")
OUT = Path("experiments/figures")
OUT.mkdir(exist_ok=True)
bands = pd.read_csv(XAI / "00-band-ablation/band_ablation.csv")
changes = bands.query("model == 'pool-128d'").pivot(index="class", columns="band", values="drop_p_true")
changes = 100 * changes.loc[CLASS_NAMES, ["delta", "theta", "alpha", "sigma", "beta"]]
fig, ax = plt.subplots(figsize=(6.2, 3.1), layout="constrained")
limit = changes.abs().max().max()
image = ax.imshow(changes, cmap=DIVERGING, vmin=-limit, vmax=limit, aspect="auto")
for i, row in enumerate(changes.to_numpy()):
    for j, value in enumerate(row):
        ax.text(j, i, f"{value:+.0f}", ha="center", va="center")
        ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, edgecolor="0.45", linewidth=.6))
ax.set(xticks=range(5), xticklabels=changes.columns, yticks=range(5), yticklabels=changes.index,
       xlabel="Frequency band removed", ylabel="True sleep stage")
fig.colorbar(image, ax=ax, label="Change in true-stage\nprobability (pp)")
fig.savefig(OUT / "xai_selected_bands.pdf")

# Deletion curves; random order is the reading guide: below it = faithful explanation, above it = poor.
deletion = pd.read_csv(XAI / "01-faithfulness/deletion.csv").query("model == 'pool-128d'")
styles = {"occlusion": ("Occlusion", "green", "o"), "ig": ("Integrated gradients", "blue", "s"), "attention": ("Attention", "orange", "^")}
fig, axes = plt.subplots(1, 2, figsize=(7.3, 3.3), sharey=True, layout="constrained")
for ax, (branch, title) in zip(axes, [("time", "Time input"), ("freq", "Frequency input")]):
    curves = 100 * deletion[deletion["input"] == branch].pivot(index="fraction", columns="method", values="p")
    x = 100 * curves.index
    ax.fill_between(x, 0, curves["random"], color=FILL["green"], alpha=.45, lw=0)
    ax.fill_between(x, curves["random"], 100, color=FILL["orange"], alpha=.45, lw=0)
    ax.text(97, 79, "Poor: above random", color=EDGE["orange"], ha="right", va="center", fontsize=10)
    ax.text(3, 6, "Faithful: below random", color=EDGE["green"], ha="left", va="center", fontsize=10)
    ax.plot(x, curves["random"], color="black", ls="--", lw=2, label="Random")
    for method, (label, color, marker) in styles.items():
        ax.plot(x, curves[method], color=EDGE[color], marker=marker, markerfacecolor=FILL[color], ms=5, lw=1.2, label=label)
    ax.set_title(title, fontsize=11)
    ax.set(xlabel="Segments deleted, most important first (%)", xlim=(0, 100), ylim=(0, 85))
    ax.grid(axis="y")
axes[0].set_ylabel("Confidence (%)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper left", frameon=False, ncol=4, fontsize=10)
fig.savefig(OUT / "xai_selected_deletion.pdf")

# Sanity check: rank correlation with the trained model while layers are re-initialised from output to input.
sanity = pd.read_csv(XAI / "02-sanity/sanity.csv").query("model == 'pool-128d'")
stages = ["trained", "fc2", "fc1", "block 3", "block 2", "block 1", "convs"]
fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.5), sharey=True, layout="constrained")
for ax, (method, title) in zip(axes, [("attention", "Attention"), ("ig", "Integrated gradients")]):
    ax.axhline(0, color="0.6", lw=.8)
    for branch, label, color, marker in [("time", "Time input", "blue", "o"), ("freq", "Frequency input", "orange", "s")]:
        rho = sanity.query("method == @method and input == @branch").set_index("stage").loc[stages, "spearman"]
        ax.plot(range(len(stages)), rho, color=EDGE[color], marker=marker, markerfacecolor=FILL[color], lw=1.2, ms=6, label=label)
    ax.set_title(title, fontsize=11)
    ax.set_xticks(range(len(stages)), ["none", "FC 5", "FC 128"] + stages[3:], rotation=35, ha="right", rotation_mode="anchor")
    ax.grid(axis="y")
axes[0].set(ylabel="Rank correlation", ylim=(-.8, 1.15), yticks=[-.5, 0, .5, 1])
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper left", frameon=False, ncol=2)
fig.supxlabel("Last layer re-initialised (all layers to its left are too)", fontsize=11)
fig.savefig(OUT / "xai_selected_sanity.pdf")
