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
    ├── stage1_train.py
    ├── stage2/               # dataset.py (k-epoch windows, chunks), utils.py
    ├── stage2_frozen.py
    ├── stage2_finetune.py
    ├── xai/                  # explainer.py (attention, IG, occlusion), band_ablation.py, faithfulness.py, sanity.py
    ├── summarize.py
    ├── plot_stage1.py
    └── plot_stage2.py
```

## Commands

```bash
# 1. download and prepare data
python -m src.sleepedf

# 2. train (early stopping on the val split)
python -m src.stage1_train configs/satelight.yaml

# 3. evaluate (add --test to open the held-out test set, once at the end)
python -m src.evaluate configs/satelight.yaml --test

# 4. stage 2: frozen Stage 1, k sweep (best k on val loss), then fine-tune Stage 1 at best k
python -m src.stage2_frozen experiments/stage_2/00-frozen-k-sweep/config.yaml
python -m src.stage2_finetune experiments/stage_2/02-finetune/config.yaml

# 5. results table + report figures
python -m src.summarize
python -m src.plot_stage1
python -m src.plot_stage2

# 6. explainability (band removal, deletion faithfulness, sanity check)
bash scripts/run_xai.sh
```

## TODO

- [ ] Stage 2: re-check the cached-train-feature bias (Stage-1 eval-mode accuracy on train vs val); if train is much higher, try cross-fitting

