#!/usr/bin/env bash
# CMA-ES on the linear policy class (cma_linear.py), seed 0, as a yardstick for
# how good linear policies get vs linear PPO (200M grid, w16 d0).
#
#   scratch:  W=0 start, 200M env steps, P=256 x 8 episodes (1M steps/gen)
#             n1 full CMA; n4 full + sep; n8 sep (full CMA's covariance
#             learning rate is too small at 2470 params for 200 generations)
#   warm:     start from the PPO linear run at 200M (seed 3, grid), 100M more,
#             sigma0 0.02: is PPO's solution a local optimum CMA-ES can improve?
#
# Waits for the whitening queue (tmux session 'whiten') to finish first so the
# two don't share the GPU. Resumable per run. Stop: tmux kill-session -t cma
#   tmux new -d -s cma 'bash experiment/original_idea/sweep_cma_linear.sh'

set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA="$ROOT/experiment/__data__"
OUT="$DATA/cma_linear"
LOG="$OUT/queue.out"
PY="$ROOT/experiment/mujoco_playground/.venv/bin/python"
CMA="$ROOT/experiment/original_idea/cma_linear.py"
mkdir -p "$OUT/_logs"

while tmux has-session -t whiten 2>/dev/null; do sleep 60; done

ppo_run() {  # $1=n -> grid linear run, seed 3
    ls -d "$DATA"/directed_capacity_sweep_200M/insect_n_n"$1"_w16_d0_seed3-*/ | head -1
}

run() {  # $1=label, rest = cma_linear.py args
    local label=$1; shift
    if grep -q "^done $label" "$LOG" 2>/dev/null; then echo "----- $label done, skipping" | tee -a "$LOG"; return; fi
    echo "===== $label ($(date '+%F %H:%M:%S'))" | tee -a "$LOG"
    "$PY" "$CMA" --out-dir "$OUT" --seed 0 "$@" > "$OUT/_logs/$label.log" 2>&1
    local rc=$?
    grep -E "^\[ *[0-9]+\]" "$OUT/_logs/$label.log" | tail -1 | tee -a "$LOG"
    if (( rc == 0 )); then echo "done $label" >> "$LOG"; else echo "!!!!! $label FAILED (exit $rc)" | tee -a "$LOG"; fi
}

run n4_cma          --n 4 --budget 200e6
run n4_sepcma       --n 4 --budget 200e6 --diagonal
run n1_cma          --n 1 --budget 200e6
run n8_sepcma       --n 8 --budget 200e6 --diagonal
run n4_warm         --n 4 --budget 100e6 --sigma0 0.02 --init-from "$(ppo_run 4)"
run n8_warm_sep     --n 8 --budget 100e6 --sigma0 0.02 --diagonal --init-from "$(ppo_run 8)"
echo "cma queue complete ($(date '+%F %H:%M:%S'))" | tee -a "$LOG"
