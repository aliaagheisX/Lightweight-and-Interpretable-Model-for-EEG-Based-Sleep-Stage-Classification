# Written by Claude Opus 5.5 (claude-opus-5-5). User prompt: "Can we do other expirements releates to XAI explainability"
# -> "Yes lets write code install libs and queue expirements" (experiment 2: is attention a faithful explanation?)
#
# python -m src.xai.faithfulness experiments/xai/01-faithfulness/config.yaml
# On n_per_class correctly classified val epochs per class: rank input segments by each method (attention, IG,
# occlusion, random), delete the top fraction of segments (replace by the epoch mean), track p(predicted class).
# Faster drop = more faithful. AOPC = mean over fractions of (p_0 - p_fraction); higher is better.
# -> <output_dir>/<name>/{deletion.csv, aopc.csv, config.yaml}, experiments/figures/{xai_deletion.pdf, xai_examples.pdf}
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

from src.constants import CLASS_NAMES, DATA_SAMPLE_FREQ
from src.evaluate import predict
from src.sleepedf import SleepEDFDataset
from src.stage2.utils import load_stage1
from src.xai.explainer import Explainer

INPUTS = ["time", "freq"]


def main(cfg_path):
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    explain_cfg, device = cfg["explain"], cfg["run"]["device"]
    run_dir = Path(cfg["run"].get("output_dir", "experiments")) / cfg["run"]["name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(Path(cfg_path).read_text())
    val = SleepEDFDataset.from_npz(load_stage1(next(iter(cfg["models"].values())), "cpu")[1]["val"])
    fractions = np.linspace(0, 1, explain_cfg["n_fractions"])

    curves, examples = [], {}  # examples: method -> time-segment importance of one epoch per class (first model)
    for model_name, stage1_run in cfg["models"].items():
        model = load_stage1(stage1_run, device)[0]
        explainer = Explainer(model, explain_cfg["segment_time"], explain_cfg["segment_freq"], explain_cfg["ig_steps"])
        # same seed -> each model gets its own correctly classified epochs, n_per_class per class
        pred = predict(model, val).argmax(1).numpy()
        rng, y = np.random.default_rng(explain_cfg["seed"]), val.y.numpy()
        rows = np.concatenate([rng.choice(np.where((y == c) & (pred == c))[0], explain_cfg["n_per_class"], replace=False)
                               for c in range(len(CLASS_NAMES))])
        for start in tqdm(range(0, len(rows), explain_cfg["batch_size"]), desc=model_name):
            batch = rows[start:start + explain_cfg["batch_size"]]
            x_time, x_freq = val.x_time[batch].to(device), val.x_freq[batch].to(device)
            target = torch.as_tensor(pred[batch], device=device)
            for method in explain_cfg["methods"]:
                importance = explainer.explain(method, x_time, x_freq, target)
                for which, name in enumerate(INPUTS):
                    for fraction in fractions:
                        p = explainer.delete(x_time, x_freq, target, importance[which], which, fraction)
                        curves += [{"model": model_name, "method": method, "input": name, "fraction": fraction, "row": r, "p": v}
                                   for r, v in zip(batch, p.cpu().numpy())]
        if model_name == next(iter(cfg["models"])):
            example_rows = rows[::explain_cfg["n_per_class"]]  # first sampled epoch of each class
            x_time, x_freq = val.x_time[example_rows].to(device), val.x_freq[example_rows].to(device)
            target = torch.as_tensor(pred[example_rows], device=device)
            examples = {method: explainer.explain(method, x_time, x_freq, target)[0].cpu().numpy() for method in explain_cfg["methods"]}

    df = pd.DataFrame(curves)
    deletion = df.groupby(["model", "method", "input", "fraction"]).p.mean().reset_index()
    deletion.to_csv(run_dir / "deletion.csv", index=False)
    start_p = df[df.fraction == 0].set_index(["model", "method", "input", "row"]).p
    df["drop"] = start_p.loc[list(zip(df.model, df.method, df["input"], df.row))].values - df.p.values
    aopc = df.groupby(["model", "input", "method"])["drop"].mean().unstack("method")[explain_cfg["methods"]]
    aopc.to_csv(run_dir / "aopc.csv")
    print("AOPC (higher = more faithful)\n", aopc.round(3))

    # ---------- deletion curves: rows = input, columns = model ----------
    models = list(cfg["models"])
    fig, axes = plt.subplots(len(INPUTS), len(models), figsize=(3.3 * len(models), 5.4), sharey=True, squeeze=False)
    for i, name in enumerate(INPUTS):
        for j, model_name in enumerate(models):
            ax = axes[i, j]
            for method in explain_cfg["methods"]:
                d = deletion[(deletion.model == model_name) & (deletion.method == method) & (deletion["input"] == name)]
                ax.plot(100 * d.fraction, d.p, marker="o", ms=3, label=f"{method} ({aopc.loc[(model_name, name), method]:.2f})",
                        color="0.5" if method == "random" else None, ls="--" if method == "random" else "-")
            ax.set(title=f"{model_name}: {name} input", xlabel="Segments deleted (%)", ylabel="p(predicted class)" if j == 0 else None)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=6, title="AOPC", title_fontsize=6)
    fig.tight_layout()
    Path("experiments/figures").mkdir(exist_ok=True)
    fig.savefig("experiments/figures/xai_deletion.pdf")

    # ---------- examples: first model, one epoch per class, time signal + each method's segment importance ----------
    fig, axes = plt.subplots(1 + len(explain_cfg["methods"]), len(example_rows), figsize=(3 * len(example_rows), 1.1 * (2 + len(explain_cfg["methods"]))),
                             sharex=True, squeeze=False, gridspec_kw={"height_ratios": [2] + [0.6] * len(explain_cfg["methods"])})
    seconds = np.arange(val.x_time.shape[-1]) / DATA_SAMPLE_FREQ
    for j, row in enumerate(example_rows):
        axes[0, j].plot(seconds, val.x_time[row, 0].numpy(), lw=0.5, color="k")
        axes[0, j].set_title(f"{CLASS_NAMES[val.y[row]]} ({models[0]})", fontsize=9)
        for i, method in enumerate(explain_cfg["methods"], start=1):
            importance = examples[method][j]
            axes[i, j].imshow(importance[None] / importance.max(), aspect="auto", cmap="viridis", extent=[0, seconds[-1], 0, 1])
            axes[i, j].set_yticks([])
            if j == 0:
                axes[i, j].set_ylabel(method, rotation=0, ha="right", va="center", fontsize=8)
        axes[-1, j].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig("experiments/figures/xai_examples.pdf")


if __name__ == "__main__":
    main(sys.argv[1])
