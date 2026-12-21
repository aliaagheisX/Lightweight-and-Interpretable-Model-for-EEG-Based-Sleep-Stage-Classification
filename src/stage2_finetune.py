# Written by Claude Opus 5.5 (claude-opus-5-5). User prompt: "let's write two scripts and dataset for now and inside
# experiements/stage_2/ add expirements folders with config" (+ "I want to try both freeze stage 1 and tune stage 1
# when runing stage 2", "I prefer two scripts", "break main functions use train() and save()")
#
# Stage 2 with Stage 1 FINE-TUNED: a batch = chunk_len consecutive window centres of one night; Stage 1 runs once on
# the epochs those windows need (cost ~ Stage 1 x (1 + (k-1)/chunk_len)), then all windows are built from the features.
# k and the starting head come from the frozen sweep (k_from: best_k.json): head first, then everything (LP-FT).
# Stage 1 uses a smaller learning rate than the head.
# python -m src.stage2_finetune experiments/stage_2/02-finetune/config.yaml
# -> <output_dir>/<name>/seed_<seed>/{best.pt, history.csv, metrics.json, val_preds.npz, config.yaml}
import os
import copy
import json
import yaml
import wandb
from pathlib import Path
from dotenv import load_dotenv
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm.auto import tqdm
from torch.utils.data import DataLoader

from src.constants import N_CLASSES
from src.sleepedf import SleepEDFDataset
from src.models import count_params
from src.evaluate import compute_metrics, log_metrics, save_preds
from src.stage2.dataset import ChunkDataset
from src.stage2.utils import load_stage1, extract, predict_windows

load_dotenv()


def train(cfg, stage1, head, k, train_ds, val_ds, device):
    """Fine-tune Stage 1 + head on k-epoch windows, early stopping on val loss -> history, best."""
    train_cfg, pad = cfg["train"], cfg["context"]["pad"]
    train_idx, train_full = ChunkDataset.window_index(train_ds.night, k, pad)
    val_idx, val_full = ChunkDataset.window_index(val_ds.night, k, pad)
    rows = torch.arange(len(train_ds)) if pad != "skip" else torch.where(train_full)[0]  # skip: full windows only
    loader = DataLoader(ChunkDataset(train_ds.night, rows, train_cfg["chunk_len"]), batch_size=None, shuffle=True)
    optimizer_cfg = dict(train_cfg["optimizer"])
    optimizer = getattr(torch.optim, optimizer_cfg.pop("name"))(
        [{"params": stage1.parameters(), "lr": train_cfg["lr_stage1"]}, {"params": head.parameters(), "lr": train_cfg["lr_head"]}], **optimizer_cfg)

    history, best, wait = [], {}, 0
    for epoch in range(train_cfg["max_epochs"]):
        stage1.train()
        # BatchNorm keeps Stage 1's running statistics: a batch is consecutive epochs of one night (mostly one stage),
        # so its mean/std is not representative of the data and would shift the statistics used at evaluation
        stage1.apply(lambda module: module.eval() if isinstance(module, nn.BatchNorm1d) else None)
        head.train()
        loss_sum, correct, n_seen = 0.0, 0, 0
        for centres in tqdm(loader, desc=f"epoch {epoch}", leave=False):
            need = train_idx[centres]                                      # (L, k) rows, -1 = zero padding
            lo, hi = need[need >= 0].min().item(), need.max().item()
            feats = stage1.features(train_ds.x_time[lo:hi + 1].to(device), train_ds.x_freq[lo:hi + 1].to(device))
            logits = head(ChunkDataset.gather_windows(feats, torch.where(need >= 0, need - lo, -1).to(device)))
            y = train_ds.y[centres].to(device)
            loss = F.cross_entropy(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n_seen += len(y)

        val_feats, val_stage1_logits = extract(stage1, val_ds, cfg["eval"]["batch_size"])
        val_logits = predict_windows(head, val_feats, val_stage1_logits, val_idx, val_full, pad, cfg["eval"]["batch_size"])
        val_metrics = compute_metrics(val_ds.y, val_logits)
        row = {"epoch": epoch, "train_loss": loss_sum / n_seen, "train_acc": correct / n_seen, **{f"val_{key}": v for key, v in val_metrics.items()}}
        history.append(row)
        log_metrics({key: v for key, v in row.items() if key != "epoch"}, "train", step=epoch)
        if not best or val_metrics["loss"] < best["metrics"]["loss"]:  # early stopping on val loss
            best, wait = {"stage1": copy.deepcopy(stage1.state_dict()), "head": copy.deepcopy(head.state_dict()),
                          "metrics": val_metrics, "epoch": epoch, "logits": val_logits}, 0
        else:
            wait += 1
            if wait >= train_cfg["early_stopping_patience"]:
                break
    return history, best


def save(run_dir, cfg, k, history, best, n_params, val_ds):
    """Checkpoint (Stage 1 + head, enough to rebuild the context model) + everything visualization needs."""
    model_cfg = torch.load(Path(cfg["stage1_run"]) / "best.pt", map_location="cpu")["model_cfg"]
    torch.save({"stage1": best["stage1"], "head": best["head"], "model_cfg": model_cfg, "k": k, "pad": cfg["context"]["pad"],
                "stage1_run": cfg["stage1_run"], "epoch": best["epoch"]}, run_dir / "best.pt")
    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
    (run_dir / "metrics.json").write_text(json.dumps({"best_epoch": best["epoch"], "k": k, "n_params": n_params, "val": best["metrics"]}, indent=2))
    save_preds(run_dir / "val_preds.npz", val_ds.y, best["logits"], val_ds.subject)


def main(cfg_path):
    wandb.login(key=os.environ["WANDB_KEY"])
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    seed, device = cfg["run"].get("seed", 42), cfg["run"]["device"]
    run_dir = Path(cfg["run"].get("output_dir", "experiments")) / cfg["run"]["name"] / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(Path(cfg_path).read_text())
    torch.manual_seed(seed)

    stage1, data_cfg = load_stage1(cfg["stage1_run"], device)
    train_ds, val_ds = SleepEDFDataset.from_cfg(data_cfg)
    frozen = json.loads(Path(cfg["context"]["k_from"]).read_text())  # best k + its head from the frozen sweep
    k = frozen["k"]
    head = nn.Linear(stage1.fc1.out_features * k, N_CLASSES).to(device)
    head.load_state_dict(torch.load(frozen["head"], map_location=device)["head"])

    wandb_run = wandb.init(project=cfg["run"]["wandb_project"], group=cfg["run"]["name"], name=f"seed_{seed}/k_{k}", config=cfg)
    history, best = train(cfg, stage1, head, k, train_ds, val_ds, device)
    log_metrics(best["metrics"], "best_val")
    wandb_run.summary.update({f"best_val/{key}": v for key, v in best["metrics"].items()} | {"best_epoch": best["epoch"], "k": k})
    wandb_run.finish()
    save(run_dir, cfg, k, history, best, count_params(stage1) + count_params(head), val_ds)


if __name__ == "__main__":
    import sys
    main(sys.argv[1])
