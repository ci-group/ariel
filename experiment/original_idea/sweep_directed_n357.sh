#!/usr/bin/env bash
# Fill in the odd sizes of the 200M directed capacity grid: n = 3, 5, 7.
#
# Same cells and settings as the existing grid (n {1,2,4,6,8} × seeds 0-4):
# linear (w16 d0) + w16/w64 × d1/d3 + w256 × d1/d3 = 7 architectures,
# 200M steps, 34 evals, critic 256x3, written to directed_capacity_sweep_200M
# so plot_grid_200M.py / plot_efficiency.py pick the cells up automatically.
#
# Seed-major order: seed 0 for every (n, arch) before seed 1, and so on, so
# stopping early leaves n=3,5,7 with the same seed count everywhere.
#
# Estimated cost (interpolated from the n=4/6/8 seed-3/4 runs):
#   n3 ~2.1 h, n5 ~2.9 h, n7 ~3.9 h per seed  ->  ~9 h per seed, ~45 h for 0-4.
#
# A GPU check runs before each batch; if CUDA fails to initialise the queue
# stops instead of burning through every run as a fast failure.
# Resumable (finished runs are skipped). Stop with: tmux kill-session -t n357
#
#   tmux new -d -s n357 'bash experiment/original_idea/sweep_directed_n357.sh'
#   SEEDS_N357="5 6" bash ...   # override the seed list

set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA="$ROOT/experiment/__data__"
LOG="$DATA/n357_sweep.out"
SWEEP="$ROOT/experiment/original_idea/sweep_directed.sh"
PY="$ROOT/experiment/mujoco_playground/.venv/bin/python"
SEED_LIST="${SEEDS_N357:-0 1 2 3 4}"

gpu_ok() {
    if ! "$PY" -c "import jax; assert jax.devices()[0].platform == 'gpu'" >/dev/null 2>&1; then
        echo "!!!!! GPU unavailable ($(date '+%F %H:%M:%S')) — stopping queue; rerun to resume" | tee -a "$LOG"
        exit 1
    fi
}

grid() {  # $1=N $2=WIDTHS $3=DEPTHS $4=SEED $5=LINEAR
    gpu_ok
    N_LIST="$1" WIDTHS="$2" DEPTHS="$3" SEEDS="$4" LINEAR_BASELINE="$5" \
    NUM_TIMESTEPS=200000000 NUM_EVALS=34 OUTDIR="$DATA/directed_capacity_sweep_200M" \
        bash "$SWEEP" 2>&1 | tee -a "$LOG"
}

for s in $SEED_LIST; do
    echo "##### seed $s, n=3,5,7 all cells ($(date '+%F %H:%M:%S'))" | tee -a "$LOG"
    for n in 3 5 7; do
        grid "$n" "16 64" "1 3" "$s" 1   # linear (w16 d0) + w16/w64 × d1/d3
        grid "$n" "256" "1 3" "$s" 0
    done
done
echo "n357 queue complete ($(date '+%F %H:%M:%S'))" | tee -a "$LOG"
