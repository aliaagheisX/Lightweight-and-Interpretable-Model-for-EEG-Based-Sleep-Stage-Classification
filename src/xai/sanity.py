# Written by Claude Opus 5.5 (claude-opus-5-5). User prompt: "Can we do other expirements releates to XAI explainability"
# -> "Yes lets write code install libs and queue expirements" (experiment 3: model-randomisation sanity check, Adebayo 2018)
#
# python -m src.xai.sanity experiments/xai/02-sanity/config.yaml
# Re-initialise the model's weights layer by layer from the top (fc2 -> fc1 -> blocks 3..1 -> convs, cascading) and
# measure the Spearman rank correlation of each method's segment importance with the trained model's.
# An explanation of the model should change (correlation -> 0); one that stays ~1 does not depend on what the model learned.
# Weights only (Linear, Conv1d, attention projections); BatchNorm statistics are kept.
# -> <output_dir>/<name>/{sanity.csv, config.yaml}, experiments/figures/xai_sanity.pdf
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.constants import CLASS_NAMES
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
    torch.manual_seed(explain_cfg["seed"])

    rows = []
    for model_name, stage1_run in cfg["models"].items():
        model = load_stage1(stage1_run, device)[0]
        pred = predict(model, val).argmax(1).numpy()
        rng, y = np.random.default_rng(explain_cfg["seed"]), val.y.numpy()
        sample = np.concatenate([rng.choice(np.where((y == c) & (pred == c))[0], explain_cfg["n_per_class"], replace=False)
                                 for c in range(len(CLASS_NAMES))])
        x_time, x_freq = val.x_time[sample].to(device), val.x_freq[sample].to(device)
        target = torch.as_tensor(pred[sample], device=device)  # explain the trained model's prediction at every stage
        explainer = Explainer(model, explain_cfg["segment_time"], explain_cfg["segment_freq"], explain_cfg["ig_steps"])
        explain = lambda method: [torch.cat(parts) for parts in zip(*[explainer.explain(method, x_time[i:i + explain_cfg["batch_size"]],
                                  x_freq[i:i + explain_cfg["batch_size"]], target[i:i + explain_cfg["batch_size"]])
                                  for i in range(0, len(sample), explain_cfg["batch_size"])])]
        trained = {method: explain(method) for method in explain_cfg["methods"]}

        for stage, prefixes in [("trained", [])] + list(cfg["cascade"].items()):
            for name, module in model.named_modules():  # cascading: earlier stages stay randomised
                if name.startswith(tuple(prefixes)) and isinstance(module, (nn.Linear, nn.Conv1d)):
                    module.reset_parameters()
                elif name.startswith(tuple(prefixes)) and isinstance(module, nn.MultiheadAttention):
                    module._reset_parameters()
            for method in explain_cfg["methods"]:
                now = explain(method)
                for which, input_name in enumerate(INPUTS):
                    rows.append({"model": model_name, "stage": stage, "method": method, "input": input_name,
                                 "spearman": Explainer.rank_correlation(trained[method][which], now[which]).mean().item()})
            print(model_name, stage, {r["method"] + "/" + r["input"]: round(r["spearman"], 3) for r in rows[-2 * len(explain_cfg["methods"]):]})

    df = pd.DataFrame(rows)
    df.to_csv(run_dir / "sanity.csv", index=False)

    # ---------- rank correlation with the trained model vs randomised layers: rows = input, columns = model ----------
    models, stages = list(cfg["models"]), ["trained"] + list(cfg["cascade"])
    fig, axes = plt.subplots(len(INPUTS), len(models), figsize=(3.3 * len(models), 5.4), sharey=True, squeeze=False)
    for i, input_name in enumerate(INPUTS):
        for j, model_name in enumerate(models):
            ax = axes[i, j]
            for method in explain_cfg["methods"]:
                d = df[(df.model == model_name) & (df.method == method) & (df["input"] == input_name)].set_index("stage").loc[stages]
                ax.plot(range(len(stages)), d.spearman, "o-", ms=3, label=method)
            ax.axhline(0, color="0.6", lw=0.8)
            ax.set(title=f"{model_name}: {input_name} input", xticks=range(len(stages)), ylabel="Spearman vs trained" if j == 0 else None)
            ax.set_xticklabels(stages, rotation=45, ha="right", fontsize=7)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
    fig.tight_layout()
    Path("experiments/figures").mkdir(exist_ok=True)
    fig.savefig("experiments/figures/xai_sanity.pdf")


if __name__ == "__main__":
    main(sys.argv[1])
