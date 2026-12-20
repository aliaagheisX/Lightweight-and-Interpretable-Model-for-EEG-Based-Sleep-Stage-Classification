# Written by Claude Opus 5.5 (claude-opus-5-5)
# User prompt: "evaluate.py also run on validations of folds and whole metrics logging and reporting and other
# functions utils to log in train and validation and full evaluation with all metrics" (+ wandb via WANDB_KEY in .env);
# "remove all stupid conditions from evaluate.py ... small functions with only one use remove it ... there will
# always be wandb inside .env"; "use tqdm in both eval and train loops"; "swutch to dataloader";
# "remove scalars make it use only inside evaluate" (confusion matrix only in the eval report);
# "let's make them all configurable with defaults current behaviour": reads <output_dir>/<name>/seed_<seed>/, data.z_score;
# "make all training use validation without cv folds ... save it inside in data processed npz file like train and test
# And in config read val_path or val_pct" (no folds: one model on val, and on test with --test)
#
# python -m src.evaluate configs/satelight.yaml          -> the trained model on the val split
# python -m src.evaluate configs/satelight.yaml --test   -> also the held-out test set (do this ONCE, at the end)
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
    """Predict ds, save its preds to out/<name>.npz -> metrics (with confusion matrix)."""
    logits = predict(model, ds, cfg["eval"]["batch_size"])
    save_preds(out / f"{name}.npz", ds.y, logits, ds.subject)
    return metrics_with_confusion(ds.y, logits)


def main(cfg_path, test=False):
    wandb.login(key=os.environ["WANDB_KEY"])

    cfg = yaml.safe_load(Path(cfg_path).read_text())
    seed = cfg["run"].get("seed", 42)
    run_dir = Path(cfg["run"].get("output_dir", "experiments")) / cfg["run"]["name"] / f"seed_{seed}"
    out = run_dir / "eval"
    out.mkdir(parents=True, exist_ok=True)
    device = cfg["run"]["device"]
    wb = wandb.init(project=cfg["run"]["wandb_project"], group=cfg["run"]["name"], name=f"seed_{seed}/eval", config=cfg)

    model = load_checkpoint(run_dir / "best.pt", device)
    _, val_dataset = SleepEDFDataset.from_cfg(cfg["data"])
    rows = {"val": evaluate_split(model, val_dataset, cfg, "val", out)}
    if test:  # held-out test set: the only place it is ever opened, once, at the very end
        test_dataset = SleepEDFDataset.from_npz(cfg["data"]["test"], cfg["data"].get("z_score", False))
        rows["test"] = evaluate_split(model, test_dataset, cfg, "test", out)
    report = {"splits": rows, "n_params": count_params(model)}

    cols = ["acc", "mf1", "kappa"] + [f"f1_{c}" for c in CLASS_NAMES]
    print(f"{'split':<8}" + "".join(f"{c:>9}" for c in cols))
    for name, m in rows.items():
        print(f"{name:<8}" + "".join(f"{m[c]:>9.4f}" for c in cols))
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(f"saved {out}/report.json")

    for name, m in rows.items():
        wb.summary.update({f"{name}/{k}": v for k, v in scalars(m).items()})
        wb.log({f"confusion/{name}": wandb.Table(columns=["true"] + CLASS_NAMES,
                                                 data=[[c] + r for c, r in zip(CLASS_NAMES, m["confusion"])])})
    wb.finish()


if __name__ == "__main__":
    main(sys.argv[1], test="--test" in sys.argv[2:])
