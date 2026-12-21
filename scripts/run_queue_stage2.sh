#!/usr/bin/env bash
# Written by GPT-6 (Codex). User prompt: "see expirements/stage_2 write script inside scripts run_queue_stage2 that run one by one wait for gpu to empty (only this process) and start running one by one with logs/stage2/....log and run script dont wait for me"
set -eu
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/miniconda3/envs/fast_env/bin/python}
mkdir -p logs/stage2
exec 9>logs/stage2/.lock
flock -n 9 || exit 1
exec >>logs/stage2/queue.log 2>&1
status() { echo "[$(date '+%F %T')] $*"; }

status "Queue started, PID $$"
for cfg in experiments/stage_2/*/*.yaml; do
    name=${cfg#experiments/stage_2/}
    name=${name%.yaml}
    log=logs/stage2/${name//\//__}.log
    module=src.stage2_frozen
    [[ $name != 02-finetune/* ]] || module=src.stage2_finetune

    status "Waiting for idle GPU before $name"
    until pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) && [[ -z $pids ]]; do
        sleep 30
    done
    checkpoint=$(awk '$1 == "stage1_run:" {print $2}' "$cfg")/best.pt
    if [[ ! -f $checkpoint ]]; then
        status "Skipped $name, missing $checkpoint" | tee -a "$log"
        continue
    fi
    status "Starting $name"
    if "$PY" -u -m "$module" "$cfg" >>"$log" 2>&1; then
        status "Finished $name"
    else
        status "Failed $name (exit $?), see $log"
    fi
done
status "Queue finished"
