#!/usr/bin/env bash
# Written by Claude Opus 5.5 (claude-opus-5-5). User prompt: "Run them one by one" (the remaining experiments, after
# "write script that monitor the two training process ... It should be script and monitor only errors"):
# train each config in order, one at a time, then evaluate it on val (never --test); a failure is logged and the queue goes on.
#
# usage: nohup setsid bash scripts/run_queue.sh [config.yaml ...] > /dev/null 2>&1 &
# logs/<config path with / -> __>.log   full output of each run
# logs/errors.log                       only errors (+ one "finished" line at the end)
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/miniconda3/envs/fast_env/bin/python}
CONFIGS=("$@")
[ ${#CONFIGS[@]} -eq 0 ] && CONFIGS=(
  experiments/00-train-stage1-self-attn/config.yaml
  experiments/01-train-stage1-mha/config.yaml
  experiments/02-ablation-branches/time-only.yaml
  experiments/02-ablation-branches/freq-only.yaml
  experiments/03-m-blocks/m1.yaml
  experiments/03-m-blocks/m2.yaml
  experiments/04-z-score/config.yaml
  experiments/00-train-stage1-self-attn/config_seed_0.yaml
  experiments/01-train-stage1-mha/config_seed_0.yaml
  experiments/00-train-stage1-self-attn/config_seed_1710.yaml
  experiments/01-train-stage1-mha/config_seed_1710.yaml
)
mkdir -p logs
ERR=logs/errors.log
err() { echo "[$(date '+%F %T')] ERROR: $*" >> "$ERR"; }

for cfg in "${CONFIGS[@]}"; do
  log="logs/$(echo "${cfg%.yaml}" | sed 's|^experiments/||; s|/|__|g').log"
  for module in src.stage1_train src.evaluate; do
    "$PY" -m "$module" "$cfg" >> "$log" 2>&1 \
      || { err "$cfg: $module exited with code $?, last lines:"; tail -n 20 "$log" | tr '\r' '\n' | tail -n 20 >> "$ERR"; break; }
  done
done
echo "[$(date '+%F %T')] finished" >> "$ERR"
