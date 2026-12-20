# SleepSatelightFTC

## Folder structure

```
.
├── configs/
│   └── satelight.yaml        # data, model, train, eval config
├── data/
│   ├── raw/mne_data/         # downloaded Sleep-EDF
│   └── processed/            # sleep_edf_78_{train,test}.npz
├── docs/                     # proposal, reference papers, report
├── experiments/              # <run name>/{fold_0..fold_9, final, eval}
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

# 2. train (10-fold CV + final model)
python -m src.stage1_train configs/satelight.yaml

# 3. evaluate (add --test to open the held-out test set, once at the end)
python -m src.evaluate configs/satelight.yaml --test
```
