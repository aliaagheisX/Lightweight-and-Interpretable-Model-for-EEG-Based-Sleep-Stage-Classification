# Written by Claude Opus 5.5 (claude-opus-5-5)
# User prompt: "write code (stage1_train.py, evaluate.py ...)": train the epoch-wise model (paper Fig. 1) with
# subject-wise 10-fold CV on the train file, then retrain on all train subjects; "save 10 folds checkpoints + best
# after training on full with their all metrics"; Adam + early stopping from config; output dir + wandb from config;
# "remove all stupid conditions ... small functions with only one use remove it" (save_artifacts inlined into run);
# "use var names easy to read use regex to replace all ... remove timing ... use tqdm in both eval and train loops";
# "swutch to dataloader" (DataLoader instead of torch.randperm over GPU tensors);
# "just create save_model and call it inside train for now and remove scalars make it use only inside evaluate"
#
# python src/stage1_train.py configs/satelight.yaml
# -> runs/<name>/{fold_0..fold_9, final}/{best.pt, history.csv, metrics.json, val_preds.npz, subjects.json}
import os
import copy
import json
import yaml
import wandb
import shutil
from pathlib import Path
from dotenv import load_dotenv
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
from torch.utils.data import DataLoader

from src.sleepedf import SleepEDFDataset
from src.models import build_from_cfg, count_params, EpochModel
from src.evaluate import compute_metrics, log_metrics, predict, save_preds

load_dotenv()

def fit(cfg: dict, train_dataset: SleepEDFDataset, val_dataset: SleepEDFDataset, device: str) -> tuple[EpochModel, list, dict]:
    """Train on train_dataset, early-stop on val_dataset loss. -> best model, per-epoch history, best val metrics, val logits."""
    train_cfg = cfg["train"]
    batch_size, patience = train_cfg.get("batch_size", 32), train_cfg.get("early_stopping_patience", 5)
    
    model = build_from_cfg(cfg["model"]).to(device)
    
    optimizer_cfg = dict(train_cfg["optimizer"])
    optimizer = getattr(torch.optim, optimizer_cfg.pop("name"))(model.parameters(), **optimizer_cfg)
    
    loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True, pin_memory=device.startswith("cuda"))
    
    history, best, wait = [], {}, 0
    for epoch in range(train_cfg["max_epochs"]):
        model.train()
        loss_sum, correct, n_seen = 0.0, 0, 0
        for (x_time, x_freq), y in tqdm(loader, desc=f"epoch {epoch}", leave=False):
            x_time, x_freq, y = x_time.to(device, non_blocking=True), x_freq.to(device, non_blocking=True), y.to(device, non_blocking=True)
            
            logits = model(x_time, x_freq)
            loss = F.cross_entropy(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n_seen += len(y)
        # run validation
        val_logits = predict(model, val_dataset, cfg["eval"]["batch_size"])
        val_metrics = compute_metrics(val_dataset.y, val_logits)
        row = {"epoch": epoch, "train_loss": loss_sum / n_seen, "train_acc": correct / n_seen,
               **{f"val_{key}": v for key, v in val_metrics.items()}}
        history.append(row)
        log_metrics({key: v for key, v in row.items() if key != "epoch"}, "train", step=epoch)
        # save best & early 
        if not best or val_metrics["loss"] < best["metrics"]["loss"]:  # early stopping on val loss (paper)
            best, wait = {"state": copy.deepcopy(model.state_dict()), "metrics": val_metrics, "epoch": epoch, "logits": val_logits}, 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best["state"])
    return model, history, best


def save_model(out: Path, model: EpochModel, cfg: dict, history: list, best: dict, train_dataset: SleepEDFDataset, val_dataset: SleepEDFDataset):
    """Checkpoint + everything visualization needs: history, metrics, subjects, val predictions."""
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "model_cfg": cfg["model"], "epoch": best["epoch"],
                "val_metrics": best["metrics"]}, out / "best.pt")
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    (out / "metrics.json").write_text(json.dumps({"best_epoch": best["epoch"], "n_params": count_params(model),
                                                  "val": best["metrics"]}, indent=2))
    (out / "subjects.json").write_text(json.dumps({"train": sorted(np.unique(train_dataset.subject).tolist()),
                                                   "val": sorted(np.unique(val_dataset.subject).tolist())}))
    save_preds(out / "val_preds.npz", val_dataset.y, best["logits"], val_dataset.subject)


def train(cfg: dict, name: str, train_dataset: SleepEDFDataset, val_dataset: SleepEDFDataset, run_dir: Path, device: str):
    """Train one model (a CV fold or final) and save everything visualization needs to run_dir/name."""
    print(f"=== {name}: train {len(np.unique(train_dataset.subject))} subjects / {len(train_dataset)} epochs, "
          f"val {len(np.unique(val_dataset.subject))} subjects / {len(val_dataset)} epochs")
    wandb_run = wandb.init(project=cfg["run"]["wandb_project"], group=cfg["run"]["name"], name=name, config=cfg)
    
    model, history, best = fit(cfg, train_dataset, val_dataset, device)
    log_metrics(best["metrics"], f"{name}/best_val")
    
    wandb_run.summary.update({f"best_val/{key}": v for key, v in best["metrics"].items()} | {"best_epoch": best["epoch"]})
    wandb_run.finish()

    save_model(run_dir / name, model, cfg, history, best, train_dataset, val_dataset)


def main(cfg_path):
    wandb.login(key=os.environ["WANDB_KEY"])
    
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    
    seed = cfg["run"].get("seed", 42)
    device = cfg["run"].get("device")
    out_dir = Path(cfg["run"].get("output_dir", "experiments"))
    
    run_dir = out_dir / cfg["run"]["name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    
    torch.manual_seed(seed)
    shutil.copy(cfg_path, run_dir / "config.yaml")

    train_full = SleepEDFDataset.from_npz(cfg["data"]["train"])
    subjects = np.random.default_rng(seed).permutation(np.unique(train_full.subject))

    # ---------- subject-wise CV on train (model selection) ----------
    cv = cfg["train"]["cv"]
    groups = np.array_split(subjects, cv["n_folds"])
    for fold in range(cv["n_folds"]) if cv["folds"] == "all" else cv["folds"]:
        train(cfg, f"fold_{fold}", train_full.subset(set(subjects) - set(groups[fold])), train_full.subset(groups[fold]), run_dir, device)

    # ---------- final model: all train subjects, a few held out only for early stopping ----------
    if cfg["train"]["final"]["enabled"]:
        n_val = round(cfg["train"]["final"]["es_val_frac"] * len(subjects))
        es_val = subjects[::-1][:n_val]  # different subjects than fold_0's val (first group)
        train(cfg, "final", train_full.subset(set(subjects) - set(es_val)), train_full.subset(es_val), run_dir, device)


if __name__ == "__main__":
    import sys
    main(sys.argv[1])
