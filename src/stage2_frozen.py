# Written by Claude Opus 5.5 (claude-opus-5-5). User prompt: "let's write two scripts and dataset for now and inside
# experiements/stage_2/ add expirements folders with config" (+ "I prefer two scripts" for freeze / fine-tune,
# "choose k using val", pad edge | zeros | skip; helpers moved to src/stage2/, resolve_k removed)
#
# Stage 2 with a FROZEN Stage-1 model: features (N, 300) are computed once, then one linear head FC(300k -> 5) per k.
# python -m src.stage2_frozen experiments/stage_2/00-frozen-k-sweep/config.yaml
# -> <output_dir>/<name>/seed_<seed>/{k_<k>/{head.pt, history.csv, metrics.json, val_preds.npz}, k_sweep.csv,
#                                     best_k.json (lowest val loss), stage1_bias.json, config.yaml}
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
from torch.utils.data import DataLoader, TensorDataset

from src.constants import N_CLASSES
from src.sleepedf import SleepEDFDataset
from src.evaluate import compute_metrics, log_metrics, save_preds
from src.stage2.dataset import ChunkDataset
from src.stage2.utils import load_stage1, extract, predict_windows

load_dotenv()


def fit_head(cfg, k, train, val, device):
    """train / val: dicts with feats, stage1_logits, y, idx, full. Early stopping on val loss -> head, history, best."""
    train_cfg, pad = cfg["train"], cfg["context"]["pad"]
    head = nn.Linear(train["feats"].shape[1] * k, N_CLASSES).to(device)
    optimizer_cfg = dict(train_cfg["optimizer"])
    optimizer = getattr(torch.optim, optimizer_cfg.pop("name"))(head.parameters(), **optimizer_cfg)
    rows = torch.arange(len(train["y"])) if pad != "skip" else torch.where(train["full"])[0]  # skip: full windows only
    loader = DataLoader(TensorDataset(rows), batch_size=train_cfg["batch_size"], shuffle=True, drop_last=True)
    y_train = train["y"].to(device)

    history, best, wait = [], {}, 0
    for epoch in range(train_cfg["max_epochs"]):
        head.train()
        loss_sum, correct, n_seen = 0.0, 0, 0
        for (batch,) in tqdm(loader, desc=f"k={k} epoch {epoch}", leave=False):
            logits = head(ChunkDataset.gather_windows(train["feats"], train["idx"][batch].to(device)))
            loss = F.cross_entropy(logits, y_train[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(batch)
            correct += (logits.argmax(1) == y_train[batch]).sum().item()
            n_seen += len(batch)

        val_logits = predict_windows(head, val["feats"], val["stage1_logits"], val["idx"], val["full"], pad, cfg["eval"]["batch_size"])
        val_metrics = compute_metrics(val["y"], val_logits)
        row = {"epoch": epoch, "train_loss": loss_sum / n_seen, "train_acc": correct / n_seen, **{f"val_{key}": v for key, v in val_metrics.items()}}
        history.append(row)
        log_metrics({key: v for key, v in row.items() if key != "epoch"}, f"k_{k}", step=epoch)
        if not best or val_metrics["loss"] < best["metrics"]["loss"]:  # early stopping on val loss (as Stage 1)
            best, wait = {"state": copy.deepcopy(head.state_dict()), "metrics": val_metrics, "epoch": epoch, "logits": val_logits}, 0
        else:
            wait += 1
            if wait >= train_cfg["early_stopping_patience"]:
                break
    head.load_state_dict(best["state"])
    return head, history, best


def main(cfg_path):
    wandb.login(key=os.environ["WANDB_KEY"])
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    seed, device, pad = cfg["run"].get("seed", 42), cfg["run"]["device"], cfg["context"]["pad"]
    run_dir = Path(cfg["run"].get("output_dir", "experiments")) / cfg["run"]["name"] / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(Path(cfg_path).read_text())

    # ---------- cache Stage-1 features (frozen, eval mode) ----------
    stage1, data_cfg = load_stage1(cfg["stage1_run"], device)
    splits = {}
    for name, ds in zip(["train", "val"], SleepEDFDataset.from_cfg(data_cfg)):
        feats, stage1_logits = extract(stage1, ds, cfg["eval"]["batch_size"])
        splits[name] = {"feats": feats, "stage1_logits": stage1_logits, "y": ds.y, "night": ds.night, "subject": ds.subject}
    # bias check (README TODO): Stage-1 accuracy on its own train subjects vs unseen val subjects, eval mode
    bias = {name: compute_metrics(s["y"], s["stage1_logits"].cpu())["acc"] for name, s in splits.items()}
    (run_dir / "stage1_bias.json").write_text(json.dumps({"stage1_acc": bias}, indent=2))
    print("Stage-1 eval-mode ACC train vs val:", bias)

    # ---------- k sweep ----------
    sweep = []
    for k in cfg["context"]["k_values"]:
        torch.manual_seed(seed)
        for s in splits.values():
            s["idx"], s["full"] = ChunkDataset.window_index(s["night"], k, pad)
        wandb_run = wandb.init(project=cfg["run"]["wandb_project"], group=cfg["run"]["name"], name=f"seed_{seed}/k_{k}", config=cfg)
        head, history, best = fit_head(cfg, k, splits["train"], splits["val"], device)
        log_metrics(best["metrics"], f"k_{k}/best_val")
        wandb_run.summary.update({f"best_val/{key}": v for key, v in best["metrics"].items()} | {"best_epoch": best["epoch"], "k": k})
        wandb_run.finish()

        out = run_dir / f"k_{k}"
        out.mkdir(exist_ok=True)
        torch.save({"head": head.state_dict(), "k": k, "pad": pad, "stage1_run": cfg["stage1_run"]}, out / "head.pt")
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        (out / "metrics.json").write_text(json.dumps({"best_epoch": best["epoch"], "val": best["metrics"]}, indent=2))
        save_preds(out / "val_preds.npz", splits["val"]["y"], best["logits"], splits["val"]["subject"])
        sweep.append({"k": k, "best_epoch": best["epoch"], **best["metrics"]})

    best_k = min(sweep, key=lambda row: row["loss"])["k"]  # k chosen on val loss
    pd.DataFrame(sweep).to_csv(run_dir / "k_sweep.csv", index=False)
    (run_dir / "best_k.json").write_text(json.dumps({"k": best_k, "head": str(run_dir / f"k_{best_k}" / "head.pt")}, indent=2))
    print(pd.DataFrame(sweep).to_string(index=False), f"\nbest k (val loss): {best_k}")


if __name__ == "__main__":
    import sys
    main(sys.argv[1])
