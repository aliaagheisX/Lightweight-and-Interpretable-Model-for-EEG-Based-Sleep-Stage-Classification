#!/usr/bin/env bash
# Written by Claude Opus 5.5 (claude-opus-5-5). User prompt: "Yes lets write code install libs and queue expirements" (XAI)
# Runs the XAI experiments one by one; logs/xai/<name>.log full output, logs/errors.log only errors + "finished".
# usage: nohup setsid bash scripts/run_xai.sh > /dev/null 2>&1 &
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/miniconda3/envs/fast_env/bin/python}
mkdir -p logs/xai
for job in "band_ablation 00-band-ablation" "faithfulness 01-faithfulness" "sanity 02-sanity"; do
  set -- $job
  log=logs/xai/$2.log
  $PY -m src.xai.$1 experiments/xai/$2/config.yaml > "$log" 2>&1 \
    || { echo "[$(date '+%F %T')] ERROR: xai/$2 failed, see $log" >> logs/errors.log; tail -20 "$log" >> logs/errors.log; }
done
echo "[$(date '+%F %T')] finished xai" >> logs/errors.log
