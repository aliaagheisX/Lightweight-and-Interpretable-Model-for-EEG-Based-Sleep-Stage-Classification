# Written by Claude Opus 5.5 (claude-opus-5-5). User prompt: "predict_window, extract, load_stage1 are all to be in
# utils or creat folder inside src called stage2 with files needed there"
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from src.evaluate import load_checkpoint
from src.stage2.dataset import ChunkDataset


def load_stage1(stage1_run, device):
    """Stage-1 run folder -> (model, data config of that run: same files + same normalisation as Stage 1)."""
    stage1_run = Path(stage1_run)
    return load_checkpoint(stage1_run / "best.pt", device), yaml.safe_load((stage1_run / "config.yaml").read_text())["data"]


@torch.inference_mode()
def extract(model, ds, batch_size=1024):
    """Eval-mode Stage-1 pass -> features (N, 300), Stage-1 logits (N, 5), both on the model's device."""
    model.eval()
    device = next(model.parameters()).device
    feats = torch.cat([model.features(x_time.to(device), x_freq.to(device))
                       for (x_time, x_freq), _ in DataLoader(ds, batch_size=batch_size)])
    return feats, model.fc2(feats)


@torch.inference_mode()
def predict_windows(head, feats, stage1_logits, idx, full, pad, batch_size=1024):
    """Stage-2 logits (CPU) for every row; with pad=skip, rows without a full window keep the Stage-1 logits."""
    logits = torch.cat([head(ChunkDataset.gather_windows(feats, idx[i:i + batch_size].to(feats.device)))
                        for i in range(0, len(idx), batch_size)])
    if pad == "skip":
        logits = torch.where(full.to(logits.device)[:, None], logits, stage1_logits)
    return logits.cpu()
