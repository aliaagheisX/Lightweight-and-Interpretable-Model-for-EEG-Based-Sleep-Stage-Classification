# Written by Claude Opus 5.5 (claude-opus-5-5). User prompt: "copy the current results to the report under stage 1
# expierements ... the table under the stage 1 should repleace experiemnt with better name and if there are images of
# confusion matrix or weights of final layer like paper do it (dont write paragraphs just number and figures)"
# (+ "confusion matrix is redundunt ... keep only the best", "add paretor curve", "Instead of writing all seed in table add mean +- std")
#
# python -m src.plot_stage1  -> experiments/figures/{stage1_table.tex, stage1_confusion.pdf, stage1_val_loss.pdf, pareto.pdf,
#                                                   stage1_attention_time.pdf, stage1_attention_freq.pdf}
# Table: one row per experiment, mean +- std over its seeds. Confusion: paper model vs ours (seed 42).
# Pareto: params vs MF1 of every Stage-1 variant (+ frozen Stage 2, k=5), front = no smaller model with higher MF1.
# Attention heatmaps = paper Figs. 4-5: attention each position receives in block 1 (mean over queries),
# for the most confident correctly classified N2 val epoch of the paper model (00, seed 42).
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.constants import CLASS_NAMES, DATA_SAMPLE_FREQ
from src.evaluate import load_checkpoint
from src.results import Results
from src.sleepedf import SleepEDFDataset

EXP, OUT = Path("experiments"), Path("experiments/figures")
NAMES = {  # experiment folder -> report name, in report order (related rows together)
    "00-train-stage1-self-attn": r"Self-attention (paper, $m{=}3$)",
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
PAPER, OURS = "00-train-stage1-self-attn", "06-pooling/attn-feat128"
NEW_ARCH = [NAMES[exp] for exp in NAMES if exp.startswith(("06-", "07-"))]  # below the separator, params in bold
seeds = {exp: sorted((EXP / exp).glob("seed_*/eval/report.json")) for exp in NAMES}
results = Results.aggregate({NAMES[exp]: [p.parent.parent for p in reports] for exp, reports in seeds.items()})
OUT.mkdir(parents=True, exist_ok=True)
plain = lambda name: name.replace("$", "").replace("{=}", "=")

# ---------- results table: mean +- std over seeds ----------
(OUT / "stage1_table.tex").write_text(Results.latex(results, NEW_ARCH))

# ---------- confusion matrices: paper model vs ours (seed 42, row-normalised) ----------
fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.1))
for ax, exp in zip(axes, [PAPER, OURS]):
    cm = np.array(json.loads((EXP / exp / "seed_42/eval/report.json").read_text())["splits"]["val"]["confusion"], dtype=float)
    cm = cm / cm.sum(1, keepdims=True)
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):
            ax.text(j, i, f"{100 * cm[i, j]:.0f}", ha="center", va="center", fontsize=8, color="white" if cm[i, j] > 0.5 else "black")
    ax.set(xticks=range(5), yticks=range(5), xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, xlabel="Predicted", ylabel="True")
    ax.set_title(f"{plain(NAMES[exp])} ({results[NAMES[exp]]['params'] / 1e3:.0f}k)", fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "stage1_confusion.pdf")

# ---------- validation loss per epoch (seed 42 of each experiment) ----------
fig, ax = plt.subplots(figsize=(7, 3.6))
for exp in NAMES:
    run = EXP / exp / "seed_42"
    if not (run / "eval/report.json").exists():
        continue
    h, best_epoch = pd.read_csv(run / "history.csv"), json.loads((run / "metrics.json").read_text())["best_epoch"]
    line, = ax.plot(h["epoch"], h["val_loss"], label=plain(NAMES[exp]), lw=1.3, ls="--" if NAMES[exp] in NEW_ARCH else "-")
    ax.plot(best_epoch, h["val_loss"][best_epoch], "o", color=line.get_color(), ms=5)
ax.set(xlabel="Epoch", ylabel="Validation loss", title="seed 42; dashed = new architecture")
ax.grid(alpha=0.3)
ax.legend(fontsize=7, ncol=2)
fig.tight_layout()
fig.savefig(OUT / "stage1_val_loss.pdf")

# ---------- Pareto: params vs MF1 (Stage 1 variants, mean +- std) + frozen Stage 2 at k=5 ----------
stage2 = Results.aggregate({  # same Stage-1 model + frozen k=5 head, all seeds
    NAMES[PAPER]: [EXP / "stage_2/00-frozen-k-sweep/seed_42/k_5"] + [EXP / f"stage_2/03-frozen-seeds/seed_{s}/k_5" for s in (0, 1710)],
    NAMES[OURS]: [EXP / f"stage_2/07-frozen-attn-pool-128/seed_{s}/k_5" for s in (42, 0, 1710)]})
fig, ax = plt.subplots(figsize=(7, 4))
points = [(r["params"], 100 * r["mean"]["mf1"]) for r in results.values()]
front = sorted(p for p in points if not any(q[0] <= p[0] and q[1] > p[1] for q in points))
ax.step([p[0] for p in front], [p[1] for p in front], where="post", color="0.6", lw=1, ls=":", label="Pareto front (Stage 1)")
seen = []  # params already labelled: a second point with the same size gets its label shifted down
for name, r in results.items():
    new = name in NEW_ARCH
    ax.errorbar(r["params"], 100 * r["mean"]["mf1"], yerr=100 * r["std"]["mf1"], fmt="o", ms=6 if new else 5, capsize=2,
                color="tab:red" if new else ("k" if name == NAMES[PAPER] else "tab:blue"))
    ax.annotate(plain(name), (r["params"], 100 * r["mean"]["mf1"]), fontsize=6, xytext=(4, 3 - 9 * seen.count(r["params"])), textcoords="offset points")
    seen.append(r["params"])
for name, r in stage2.items():
    ax.errorbar(r["params"], 100 * r["mean"]["mf1"], yerr=100 * r["std"]["mf1"], fmt="s", mfc="none", ms=7, capsize=2,
                color="tab:red" if name in NEW_ARCH else "k")
    ax.annotate(f"+ Stage 2 (k=5)", (r["params"], 100 * r["mean"]["mf1"]), fontsize=6, xytext=(4, 3), textcoords="offset points")
paper, ours = results[NAMES[PAPER]], results[NAMES[OURS]]
ax.annotate("", xy=(ours["params"], 100 * ours["mean"]["mf1"]), xytext=(paper["params"], 100 * paper["mean"]["mf1"]),
            arrowprops=dict(arrowstyle="->", color="tab:red", lw=1.2))
ax.plot([], [], "o", color="tab:blue", label="paper architecture (variants)")
ax.plot([], [], "o", color="tab:red", label="new architecture (pooling)")
ax.plot([], [], "s", mfc="none", color="0.3", label="+ frozen Stage 2, k=5")
ax.set(xscale="log", xlabel="Parameters (log)", ylabel="Validation MF1 (%)",
       title=f"paper {paper['params'] / 1e3:.0f}k -> ours {ours['params'] / 1e3:.0f}k: "
             f"{100 * (ours['params'] / paper['params'] - 1):+.0f}% params, {100 * (ours['mean']['mf1'] - paper['mean']['mf1']):+.1f} MF1")
ax.grid(alpha=0.3, which="both")
ax.legend(fontsize=7, loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "pareto.pdf")

# ---------- attention heatmaps (paper Figs. 4-5), paper model 00 seed 42 ----------
run = EXP / "00-train-stage1-self-attn/seed_42"
cfg_data = yaml.safe_load((run / "config.yaml").read_text())["data"]
val_ds = SleepEDFDataset.from_npz(cfg_data["val"], cfg_data.get("z_score", False))
preds = np.load(run / "val_preds.npz")
prob = torch.softmax(torch.as_tensor(preds["logits"]), 1).numpy()
n2 = CLASS_NAMES.index("N2")
i = int(np.argmax(np.where((preds["y"] == n2) & (prob.argmax(1) == n2), prob[:, n2], -1)))

model = load_checkpoint(run / "best.pt", "cpu").eval()
received = {}
for branch in ("time", "freq"):
    attn = getattr(model, branch).blocks[0].attn
    attn.register_forward_hook(lambda m, inp, out, b=branch: received.__setitem__(
        b, m.mha(inp[0], inp[0], inp[0], need_weights=True)[1][0].mean(0).numpy()))  # (L,) attention received
with torch.no_grad():
    model(val_ds.x_time[i:i + 1], val_ds.x_freq[i:i + 1])

for branch, x, axis, xlabel, ylabel in [
        ("time", val_ds.x_time[i, 0].numpy(), np.arange(val_ds.x_time.shape[-1]) / DATA_SAMPLE_FREQ, "Time (s)", "EEG (µV)"),
        ("freq", val_ds.x_freq[i, 0].numpy(), np.arange(val_ds.x_freq.shape[-1]) / 30, "Frequency (Hz)", "Amplitude (dB)")]:
    weight = np.interp(np.linspace(0, 1, len(x)), np.linspace(0, 1, len(received[branch])), received[branch])
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7, 3), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    top.plot(axis, x, lw=0.7, color="k")
    top.set(ylabel=ylabel, title=f"N2 val epoch #{i} (p(N2) = {prob[i, n2]:.2f})")
    bottom.imshow(weight[None], aspect="auto", cmap="viridis", extent=[axis[0], axis[-1], 0, 1])
    bottom.set(yticks=[], xlabel=xlabel)
    fig.tight_layout()
    fig.savefig(OUT / f"stage1_attention_{branch}.pdf")

print(f"{len(results)} experiments -> {OUT}/", sorted(p.name for p in OUT.iterdir()))
