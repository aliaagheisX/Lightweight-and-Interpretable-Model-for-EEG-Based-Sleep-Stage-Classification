# Written by Claude Opus 5.6 (claude-opus-5-6). User prompt: "add evaluation results on test set"
# python -m src.plot_test -> experiments/figures/{test_table.tex, test_confusion.pdf} from the saved one-time test run
# (experiments/test_final/test, made by src/evaluate_test.py; the test set itself is not opened here).
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.constants import CLASS_NAMES
from src.plot_style import EDGE, plt
from src.results import METRICS, Results
from matplotlib.colors import LinearSegmentedColormap

TEST, OUT = Path("experiments/test_final/test"), Path("experiments/figures")
NAMES = {  # name in summary.csv -> report name, in row order
    "Baseline, Stage 1 only": r"Baseline, Stage 1 only",
    "Baseline, frozen, k=5": r"Baseline, frozen, $k{=}5$",
    "Attention pooling 128-d, Stage 1 only": r"Attention pooling 128-d, Stage 1 only",
    "Attention pooling 128-d, frozen, k=5": r"Attention pooling 128-d, frozen, $k{=}5$",
    "Attention pooling 128-d, fine-tuned, k=5": r"Attention pooling 128-d, fine-tuned, $k{=}5$",
}
FINAL = "Attention pooling 128-d, frozen, k=5"
summary, runs = pd.read_csv(TEST / "summary.csv").set_index("model"), pd.read_csv(TEST / "runs.csv").set_index("model")
assert set(summary.index) == set(NAMES)
results = {NAMES[m]: {"mean": {k: summary.loc[m, f"{k}_mean"] for k in METRICS}, "std": {k: summary.loc[m, f"{k}_std"] for k in METRICS},
                      "n": int(summary.loc[m, "n"]), "params": Results.load(runs.loc[m, "run"].iloc[0])[1]} for m in NAMES}
(OUT / "test_table.tex").write_text(Results.latex(results, [NAMES[m] for m in NAMES if m.startswith("Attention")]))

# ---------- confusion matrix of the final model: % of each true stage, mean over seeds ----------
reports = [json.loads(p.read_text()) for p in sorted((TEST / "runs").glob("*.json"))]
matrices = [np.array(r["confusion"], float) for r in reports if r["model"] == FINAL]
assert len(matrices) == 3
cm = np.mean([100 * m / m.sum(1, keepdims=True) for m in matrices], axis=0)
fig, ax = plt.subplots(figsize=(4.4, 3.1), layout="constrained")
image = ax.imshow(cm, cmap=LinearSegmentedColormap.from_list("blue", ["white", "#8080FF"]), vmin=0, vmax=100, aspect="auto")
for i in range(5):
    for j in range(5):
        ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center")
        ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, edgecolor=EDGE["blue"] if i == j else "0.45",
                                   linewidth=1.6 if i == j else .6, zorder=3 if i == j else 2))
ax.set(xticks=range(5), xticklabels=CLASS_NAMES, yticks=range(5), yticklabels=CLASS_NAMES, xlabel="Predicted stage", ylabel="True stage")
fig.colorbar(image, ax=ax, label="Epochs of the true stage (%)")
fig.savefig(OUT / "test_confusion.pdf")
print(cm.round(1))
