#!/usr/bin/env bash
# Extend the 200M directed capacity grid: more depths, 30 seeds.
#
# Grid: n {1..8} × [widths {16,64,256} × depths {1,2,3} + linear (w16 d0)]
#       = 8 × 10 = 80 cells, × seeds 0-29.
# Same settings as the existing grid (200M steps, 34 evals, critic 256x3,
# fov 360, 2048 envs) and the same OUTDIR, so the runs already finished
# there (seeds 0-4 of d0/d1/d3) are skipped and plot_grid_200M.py /
# plot_efficiency.py pick up the new cells automatically.
#
# Seed-major: every cell gets seed s before any cell gets seed s+1, so you
# can stop at any point and have a balanced grid.
#
# Cost (laptop RTX 5070 Ti timings from the existing grid): training time is
# set by n, not by the network (n1 13 min ... n8 39 min per run), so one
# seed of all 80 cells is ~33 GPU-hours; seeds 5-29 ~820 GPU-hours on that
# card. Divide by the rented card's speed-up and the number of workers.
#
# Single GPU:  tmux new -d -s d30 'bash experiment/original_idea/sweep_directed_depth30.sh'
# Rented box:  bash experiment/cloud/launch_workers.sh experiment/original_idea/sweep_directed_depth30.sh
# Overrides:   SEEDS_D30="5 6 7"  N_D30="2 4 6 8"  DEPTHS_D30="1 2 3"  WIDTHS_D30="16 256"

set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA="$ROOT/experiment/__data__"
LOG="$DATA/depth30_sweep.out"
SWEEP="$ROOT/experiment/original_idea/sweep_directed.sh"
PY="$ROOT/experiment/mujoco_playground/.venv/bin/python"
SEED_LIST="${SEEDS_D30:-$(seq -s ' ' 0 29)}"
N_LIST_D30="${N_D30:-1 2 3 4 5 6 7 8}"
DEPTHS="${DEPTHS_D30:-1 2 3}"
WIDTHS="${WIDTHS_D30:-16 64 256}"

gpu_ok() {
    if ! "$PY" -c "import jax; assert jax.devices()[0].platform == 'gpu'" >/dev/null 2>&1; then
        echo "!!!!! GPU unavailable ($(date '+%F %H:%M:%S')) — stopping queue; rerun to resume" | tee -a "$LOG"
        exit 1
    fi
}

for s in $SEED_LIST; do
    echo "##### seed $s  n=[$N_LIST_D30] w=[$WIDTHS] d=[$DEPTHS]+linear ($(date '+%F %H:%M:%S'))" | tee -a "$LOG"
    gpu_ok
    N_LIST="$N_LIST_D30" WIDTHS="$WIDTHS" DEPTHS="$DEPTHS" SEEDS="$s" LINEAR_BASELINE=1 \
    NUM_ENVS=2048 NUM_TIMESTEPS=200000000 NUM_EVALS=34 \
    OUTDIR="$DATA/directed_capacity_sweep_200M" \
        bash "$SWEEP" 2>&1 | tee -a "$LOG"
done
echo "depth30 queue complete ($(date '+%F %H:%M:%S'))" | tee -a "$LOG"
