# Written by Claude Opus 5.5 (claude-opus-5-5)
# User prompt: "evaluate.py also run on validations of folds and whole metrics logging and reporting and other
# functions utils to log in train and validation and full evaluation with all metrics" (+ wandb via WANDB_KEY in .env);
# "remove all stupid conditions from evaluate.py ... small functions with only one use remove it ... there will
# always be wandb inside .env"; "use tqdm in both eval and train loops"; "swutch to dataloader";
# "remove scalars make it use only inside evaluate" (confusion matrix only in the eval report)
#
# python src/evaluate.py configs/satelight.yaml          -> every fold's CV-val + final model's es-val
# python src/evaluate.py configs/satelight.yaml --test   -> also the held-out test set (do this ONCE, at the end)
import os
import sys
import json
import yaml
from pathlib import Path

import torch
import wandb
import numpy as np
import torch.nn.functional as F
from dotenv import load_dotenv
from tqdm.auto import tqdm
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

from src.sleepedf import SleepEDFDataset
from src.constants import CLASS_NAMES, N_CLASSES
from src.models import build_from_cfg, count_params

load_dotenv()


# ==================================================================================
# Config, Wandb, Logging
# ==================================================================================
def scalars(m):
    """Metrics dict without the confusion matrix (report rows -> wandb summary / mean+-std)."""
    return {k: v for k, v in m.items() if k != "confusion"}


def log_metrics(m, prefix, step=None):
    """Print one line + wandb.log. m: flat dict of scalars."""
    print(f"[{prefix}] step={step}", " ".join(f"{k}={v:.4f}" for k, v in m.items()))
    wandb.log({f"{prefix}/{k}": v for k, v in m.items()}, step=step)


# ==================================================================================
# Prediction + Metrics
# ==================================================================================
@torch.inference_mode()
def predict(model, dataset, batch_size=1024):
    """Eval-mode forward pass in big batches -> logits (N, 5) on CPU, in dataset order."""
    model.eval()
    device = next(model.parameters()).device
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    return torch.cat([model(x_time.to(device), x_freq.to(device)).cpu()
                      for (x_time, x_freq), _ in tqdm(loader, desc="predict", leave=False)])


def compute_metrics(y, logits):
    """All paper metrics (ACC, MF1, kappa, per-class F1) + loss. Scalars only, so train logs it as is."""
    y, logits = torch.as_tensor(y).cpu(), torch.as_tensor(logits).cpu()
    pred = logits.argmax(1).numpy()
    f1 = f1_score(y, pred, labels=range(N_CLASSES), average=None, zero_division=0)
    return {
        "loss": F.cross_entropy(logits, y).item(),
        "acc": accuracy_score(y, pred),
        "mf1": float(f1.mean()),
        "kappa": cohen_kappa_score(y, pred),
        **{f"f1_{c}": float(v) for c, v in zip(CLASS_NAMES, f1)},
    }


def metrics_with_confusion(y, logits):
    """compute_metrics + confusion matrix (rows = true, cols = predicted), for the eval report."""
    pred = torch.as_tensor(logits).argmax(1).cpu().numpy()
    return {**compute_metrics(y, logits), "confusion": confusion_matrix(torch.as_tensor(y).cpu(), pred, labels=range(N_CLASSES)).tolist()}


def save_preds(path, y, logits, subject):
    """Everything needed to re-compute any metric / plot confusion, per-subject scores, hypnograms."""
    np.savez_compressed(path, y=np.asarray(y), logits=np.asarray(logits), subject=np.asarray(subject))


# ==================================================================================
# Evaluate saved checkpoints
# ==================================================================================
def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location=device)
    model = build_from_cfg(ckpt["model_cfg"]).to(device)
    model.load_state_dict(ckpt["model"])
    return model


def evaluate_split(model, ds, cfg, name, out):
    """Predict ds, save its preds to out/<name>.npz -> (logits, metrics)."""
    logits = predict(model, ds, cfg["eval"]["batch_size"])
    save_preds(out / f"{name.replace('/', '_')}.npz", ds.y, logits, ds.subject)
    return logits, metrics_with_confusion(ds.y, logits)


def main(cfg_path, test=False):
    wandb.login(key=os.environ["WANDB_KEY"])
    
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    run_dir = Path(cfg["run"]["output_dir"]) / cfg["run"]["name"]
    out = run_dir / "eval"
    out.mkdir(parents=True, exist_ok=True)
    device = cfg["run"]["device"]
    train = SleepEDFDataset.from_npz(cfg["data"]["train"])
    wb = wandb.init(project=cfg["run"]["wandb_project"], group=cfg["run"]["name"], name="eval", config=cfg)

    rows, cv_y, cv_logits = {}, [], []

    # every trained model (fold_0..fold_k, final) on its own val subjects (subjects.json from stage1_train.py)
    for ckpt in sorted(run_dir.glob("*/best.pt")):
        name = ckpt.parent.name
        model = load_checkpoint(ckpt, device)
        val = train.subset(json.loads((ckpt.parent / "subjects.json").read_text())["val"])
        logits, rows[f"{name}/val"] = evaluate_split(model, val, cfg, f"{name}/val", out)
        if name.startswith("fold_"):
            cv_y.append(val.y), cv_logits.append(logits)

    # pooled = all folds' val predictions together (how papers report CV); also mean +- std over folds
    rows["cv_val_pooled"] = metrics_with_confusion(torch.cat(cv_y), torch.cat(cv_logits))
    folds = [m for k, m in rows.items() if k.startswith("fold_")]
    report = {"splits": rows, "n_params": count_params(model),
              "cv_val_mean_std": {k: [float(np.mean([f[k] for f in folds])), float(np.std([f[k] for f in folds]))]
                                  for k in scalars(folds[0])}}

    if test:  # held-out test set: the only place it is ever opened, by the final model
        test_ds = SleepEDFDataset.from_npz(cfg["data"]["test"])
        _, rows["final/test"] = evaluate_split(load_checkpoint(run_dir / "final/best.pt", device), test_ds, cfg, "final/test", out)

    cols = ["acc", "mf1", "kappa"] + [f"f1_{c}" for c in CLASS_NAMES]
    print(f"{'split':<16}" + "".join(f"{c:>9}" for c in cols))
    for name, m in rows.items():
        print(f"{name:<16}" + "".join(f"{m[c]:>9.4f}" for c in cols))
    print("cv val mean+-std:", {k: f"{m:.4f}+-{s:.4f}" for k, (m, s) in report["cv_val_mean_std"].items()})
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(f"saved {out}/report.json")

    for name, m in rows.items():
        wb.summary.update({f"{name}/{k}": v for k, v in scalars(m).items()})
        wb.log({f"confusion/{name}": wandb.Table(columns=["true"] + CLASS_NAMES,
                                                 data=[[c] + r for c, r in zip(CLASS_NAMES, m["confusion"])])})
    wb.finish()


if __name__ == "__main__":
    main(sys.argv[1], test="--test" in sys.argv[2:])
