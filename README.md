# SleepSatelightFTC

## Folder structure

```
.
├── configs/
│   └── satelight.yaml        # data, model, train, eval config
├── data/
│   ├── raw/mne_data/         # downloaded Sleep-EDF
│   └── processed/            # sleep_edf_78_{train,val,test}.npz
├── docs/                     # proposal, reference papers, report
├── experiments/              # <name>/seed_<seed>/{best.pt, history.csv, metrics.json, val_preds.npz, eval/}
├── notebooks/
└── src/
    ├── attention.py
    ├── constants.py
    ├── evaluate.py
    ├── models.py
    ├── sleepedf.py
    └── stage1_train.py
```

## Commands

```bash
# 1. download and prepare data
python -m src.sleepedf

# 2. train (early stopping on the val split)
python -m src.stage1_train configs/satelight.yaml

# 3. evaluate (add --test to open the held-out test set, once at the end)
python -m src.evaluate configs/satelight.yaml --test
```
