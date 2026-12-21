# Written by Claude Opus 5.5 (claude-opus-5-5). User prompt: "Can we do other expirements releates to XAI explainability"
# -> "Yes lets write code install libs and queue expirements" (experiment 1: frequency-band removal)
#
# python -m src.xai.band_ablation experiments/xai/00-band-ablation/config.yaml
# Remove one EEG band (zero-phase band-stop on the time signal, then recompute the multitaper spectrum exactly as in
# src/sleepedf.py) and measure, per true class, the drop of p(true class) and of recall on the val split.
# -> <output_dir>/<name>/{band_ablation.csv, config.yaml}, experiments/figures/xai_band_ablation.pdf
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
import yaml
from mne.time_frequency import psd_array_multitaper
from scipy.signal import butter, sosfiltfilt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.constants import CLASS_NAMES, DATA_SAMPLE_FREQ
from src.evaluate import predict
from src.sleepedf import SleepEDFDataset
from src.stage2.utils import load_stage1


def main(cfg_path):
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    run_dir = Path(cfg["run"].get("output_dir", "experiments")) / cfg["run"]["name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(Path(cfg_path).read_text())

    data_cfg = load_stage1(next(iter(cfg["models"].values())), "cpu")[1]
    val = SleepEDFDataset.from_npz(data_cfg["val"])  # raw µV (all models here use z_score false)
    x_time = val.x_time.numpy()
    variants = {"none": val}
    for band, (low, high) in cfg["bands"].items():
        sos = butter(cfg["filter_order"], [low, high], btype="bandstop", fs=DATA_SAMPLE_FREQ, output="sos")
        filtered = sosfiltfilt(sos, x_time, axis=-1).astype(np.float32)
        psd, _ = psd_array_multitaper(filtered, sfreq=DATA_SAMPLE_FREQ, fmin=0, fmax=DATA_SAMPLE_FREQ / 2,
                                      normalization="full", n_jobs=-1, verbose="error")
        variants[band] = SleepEDFDataset(filtered, (10 * np.log10(psd[..., :-1] + 1e-12)).astype(np.float32), val.y, val.subject, val.night)
        print(f"band {band} {low}-{high} Hz ready")

    rows, y = [], val.y.numpy()
    for model_name, stage1_run in cfg["models"].items():
        model = load_stage1(stage1_run, cfg["run"]["device"])[0]
        for band, ds in variants.items():
            prob = torch.softmax(predict(model, ds, cfg["eval"]["batch_size"]), 1).numpy()
            for c, cls in enumerate(CLASS_NAMES):
                rows.append({"model": model_name, "band": band, "class": cls, "p_true": prob[y == c, c].mean(),
                             "recall": (prob[y == c].argmax(1) == c).mean()})
    df = pd.DataFrame(rows)
    base = df[df.band == "none"].set_index(["model", "class"])
    df["drop_p_true"] = df.p_true.values - base.loc[list(zip(df.model, df["class"])), "p_true"].values
    df["drop_recall"] = df.recall.values - base.loc[list(zip(df.model, df["class"])), "recall"].values
    df.to_csv(run_dir / "band_ablation.csv", index=False)

    # ---------- heatmap per model: change of p(true class), class x removed band ----------
    bands = list(cfg["bands"])
    fig, axes = plt.subplots(1, len(cfg["models"]), figsize=(3.4 * len(cfg["models"]), 3), squeeze=False)
    for ax, model_name in zip(axes[0], cfg["models"]):
        grid = 100 * df[df.model == model_name].pivot(index="class", columns="band", values="drop_p_true").loc[CLASS_NAMES, bands].values
        image = ax.imshow(grid, cmap="RdBu", vmin=-60, vmax=60)
        for i in range(len(CLASS_NAMES)):
            for j in range(len(bands)):
                ax.text(j, i, f"{grid[i, j]:.0f}", ha="center", va="center", fontsize=7, color="white" if abs(grid[i, j]) > 35 else "black")
        ax.set(xticks=range(len(bands)), xticklabels=bands, yticks=range(len(CLASS_NAMES)), yticklabels=CLASS_NAMES,
               title=model_name, xlabel="Removed band")
        ax.tick_params(axis="x", labelrotation=45)
    fig.colorbar(image, ax=axes[0].tolist(), fraction=0.02, label=r"$\Delta$ p(true class) (pp)")
    Path("experiments/figures").mkdir(exist_ok=True)
    fig.savefig("experiments/figures/xai_band_ablation.pdf", bbox_inches="tight")
    print(df.pivot_table(index=["model", "class"], columns="band", values="drop_p_true").round(3))


if __name__ == "__main__":
    main(sys.argv[1])
