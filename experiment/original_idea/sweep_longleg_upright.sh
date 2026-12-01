#!/usr/bin/env bash
# Overnight queue: get insect_longleg_n walking upright and chaining targets.
#
# Main config ("best guess", 2026-11-25):
#   - policy w256 d3, critic 256x3: best (or tied) at every n in the 200M
#     insect_n capacity grid.
#   - --hinge-mass-fix: drop the duplicated 0.06 kg/hinge (n=3: -1.1 kg).
#   - --servo-kp 4 --servo-kv 0.05: with kp=1 the servo can't reach its
#     1.47 Nm stall torque (targets clip at ±pi/2), so longleg can't stand.
#     Static stance test: n=4 0.15 m (kp1) -> 0.23 m (kp4); n=6 0.12 -> 0.32.
#     Stall limit unchanged; kv scaled to keep the damping ratio.
#   - --upright-shaping: base_height (+1) and body_drag (-2) reward terms.
#   - fov 360, 2048 envs, 500M steps, 50 evals.
# Plus one ablation (n=4, original physics + shaping) to show what the
# physics fix buys.
#
# Order is priority order (n=3,4 first, then larger n, then extra seeds).
# Resumable: finished runs (non-empty training_history.json) are skipped.
#   tmux new -d -s longleg 'bash experiment/original_idea/sweep_longleg_upright.sh'
#   stop: tmux kill-session -t longleg

set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUTDIR="$ROOT/experiment/__data__/longleg_upright"
LOG_DIR="$OUTDIR/_logs"
LOG="$OUTDIR/queue.out"
PY="$ROOT/experiment/mujoco_playground/.venv/bin/python"
TRAIN="$ROOT/experiment/rl/directed_locomotion_ppo_jax.py"
STEPS="${STEPS:-500000000}"
mkdir -p "$LOG_DIR"

MAIN="--hinge-mass-fix --servo-kp 4 --servo-kv 0.05 --upright-shaping"
ABL="--upright-shaping"

# "n seed variant" in priority order.
runs=(
    "3 0 main" "4 0 main"
    "6 0 main"
    "3 1 main" "4 1 main"
    "4 0 abl"
    "8 0 main"
    "6 1 main"
    "3 2 main" "4 2 main"
)

gpu_ok() {
    "$PY" -c "import jax; assert jax.devices()[0].platform == 'gpu'" >/dev/null 2>&1
}

echo "##### longleg queue start ($(date '+%F %H:%M:%S'))  steps=$STEPS" | tee -a "$LOG"
i=0
for r in "${runs[@]}"; do
    read -r n s v <<< "$r"
    i=$((i + 1))
    if [[ $v == main ]]; then flags=$MAIN; suf="hfix_kp4_upright"; else flags=$ABL; suf="upright"; fi
    tag="insect_longleg_n_n${n}_w256_d3_${suf}_seed${s}"
    done_run=0
    for d in "$OUTDIR"/"$tag"-*/; do [[ -s "$d/training_history.json" ]] && done_run=1; done
    if (( done_run )); then
        echo "----- [$i/${#runs[@]}] $tag already done, skipping" | tee -a "$LOG"; continue
    fi
    if ! gpu_ok; then
        echo "!!!!! GPU unavailable ($(date '+%F %H:%M:%S')) — stopping; rerun to resume" | tee -a "$LOG"
        exit 1
    fi
    echo "===== [$i/${#runs[@]}] $tag  ($(date '+%F %H:%M:%S'))" | tee -a "$LOG"
    # shellcheck disable=SC2086
    "$PY" "$TRAIN" \
        --morphology insect_longleg_n --n-pairs "$n" \
        --hidden-width 256 --n-hidden-layers 3 \
        --value-hidden-layer-sizes 256,256,256 \
        --fov-deg 360 --num-envs 2048 \
        --num-timesteps "$STEPS" --num-evals 50 \
        --seed "$s" $flags \
        --outdir "$OUTDIR" \
        > "$LOG_DIR/$tag.log" 2>&1
    rc=$?
    grep -E "^\[ *[0-9]+\]" "$LOG_DIR/$tag.log" | tail -1 | tee -a "$LOG"
    grep -E "rollout length" "$LOG_DIR/$tag.log" | tee -a "$LOG"
    (( rc != 0 )) && echo "!!!!! $tag FAILED (exit $rc) — see $LOG_DIR/$tag.log" | tee -a "$LOG"
done
echo "longleg queue complete ($(date '+%F %H:%M:%S'))" | tee -a "$LOG"
