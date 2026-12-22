# Written by Claude Opus 5.6 (claude-opus-5-6). User prompt: "spawn an agent that run models on test set (using gpu) make
# it another terminal so I see tqdm"
#
# python -m src.evaluate_test experiments/test_final/config.yaml val|test
# Evaluates every finished run of the config (Stage 1, frozen Stage 2 or fine-tuned Stage 2) on one split.
# -> <output_dir>/<split>/{runs/<run>.json (metrics + confusion), runs/<run>.npz (predictions), runs.csv, summary.csv (mean, std, n)}
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.constants import N_CLASSES
from src.evaluate import metrics_with_confusion, save_preds, scalars
from src.results import Results
from src.sleepedf import SleepEDFDataset
from src.stage2.dataset import ChunkDataset
from src.stage2.utils import load_stage1, predict_windows


def load_run(run, device):
    """-> Stage-1 model, its data config, Stage-2 part {head, k, pad} (None for a Stage-1 run)"""
    ckpt = torch.load(run / ("head.pt" if (run / "head.pt").exists() else "best.pt"), map_location=device)
    if "head" not in ckpt:
        return *load_stage1(run, device), None
    model, data_cfg = load_stage1(ckpt["stage1_run"], device)
    if "stage1" in ckpt:  # fine-tuned: Stage 1 has its own weights
        model.load_state_dict(ckpt["stage1"])
    head = nn.Linear(ckpt["head"]["weight"].shape[1], N_CLASSES).to(device)
    head.load_state_dict(ckpt["head"])
    return model, data_cfg, {"head": head.eval(), "k": ckpt["k"], "pad": ckpt["pad"]}


@torch.inference_mode()
def predict_run(model, stage2, ds, batch_size, device):
    """-> logits (N, 5) on CPU"""
    model.eval()
    feats = torch.cat([model.features(x_time.to(device), x_freq.to(device))
                       for (x_time, x_freq), _ in tqdm(DataLoader(ds, batch_size=batch_size), desc="  batches", leave=False)])
    logits = model.fc2(feats)
    if stage2 is None:
        return logits.cpu()
    idx, full = ChunkDataset.window_index(ds.night, stage2["k"], stage2["pad"])
    return predict_windows(stage2["head"], feats, logits, idx, full, stage2["pad"], batch_size)


def main(cfg_path, split):
    assert split in ("val", "test")
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    out, device, datasets, rows = Path(cfg["output_dir"]) / split, cfg["device"], {}, []
    if (out / "summary.csv").exists():
        sys.exit(f"{out}/summary.csv already exists: not evaluating {split} again")
    (out / "runs").mkdir(parents=True, exist_ok=True)

    runs = [(name, Path(run)) for name, paths in cfg["models"].items() for run in paths]
    for name, run in (bar := tqdm(runs, desc=f"{split}: runs")):
        bar.set_postfix_str(str(run.relative_to("experiments")))
        if not (run / "metrics.json").exists():
            tqdm.write(f"MISSING (not finished): {run}")
            continue
        model, data_cfg, stage2 = load_run(run, device)
        key = (data_cfg[split], data_cfg.get("z_score", False))
        if key not in datasets:
            datasets[key] = SleepEDFDataset.from_npz(*key)
            others = [np.load(data_cfg[s])["subject"] for s in ("train", "val", "test") if s != split]
            assert not set(datasets[key].subject) & set(np.concatenate(others)), "subjects shared between splits"
            tqdm.write(f"{key[0]}: {len(datasets[key])} epochs, {len(set(datasets[key].subject))} subjects, none shared with the other splits")
        ds = datasets[key]
        logits = predict_run(model, stage2, ds, cfg["batch_size"], device)
        metrics = metrics_with_confusion(ds.y, logits)
        if split == "val":  # must match the score saved at training time
            saved = Results.load(run)[0]["mf1"]
            tqdm.write(f"saved {saved:.6f}  now {metrics['mf1']:.6f}  diff {abs(saved - metrics['mf1']):.1e}  {run}")
            assert abs(saved - metrics["mf1"]) < 5e-4, "validation score not reproduced"
        else:
            tqdm.write(f"acc {metrics['acc']:.4f}  mf1 {metrics['mf1']:.4f}  kappa {metrics['kappa']:.4f}  {run}")
        file = "__".join(run.relative_to("experiments").parts)
        (out / "runs" / f"{file}.json").write_text(json.dumps({"model": name, "run": str(run), **metrics}, indent=2))
        save_preds(out / "runs" / f"{file}.npz", ds.y, logits, ds.subject)
        rows.append({"model": name, "run": str(run), **scalars(metrics)})

    df = pd.DataFrame(rows)
    df.to_csv(out / "runs.csv", index=False)
    groups = df.drop(columns="run").groupby("model", sort=False)
    summary = groups.mean().join(groups.std(), lsuffix="_mean", rsuffix="_std").assign(n=groups.size())
    summary.to_csv(out / "summary.csv")
    print((100 * groups.mean().drop(columns="loss")).round(1).assign(n=groups.size()).to_string(), f"\nsaved {out}/")


if __name__ == "__main__":
    main(*sys.argv[1:3])
