#!/usr/bin/env bash
# Does whitening the actor's observation make linear PPO converge faster?
#
# Linear policy (w16 d0), insect_n n ∈ {1,4,8}, seeds 0-2, 200M steps, 34 evals,
# critic 256x3, fov 360, 2048 envs, constant LR 3e-4: identical to the 200M
# grid except --obs-whiten (fixed regularised ZCA from make_whitening.py, actor
# obs only). Control = the grid's own w16 d0 runs (seeds 0-2).
#
# Condition number of the standardised obs: n1 ~110, n4 ~900, n8 ~1500;
# whitened 1.2-3.4. If conditioning is what slows linear PPO, the gain should
# grow with n (and n=1, already well conditioned, should barely change).
#
# Seed-major. Laptop ~1.2 h per seed, ~3.6 h total. Resumable.
#   tmux new -d -s whiten 'bash experiment/original_idea/sweep_whiten_linear.sh'

set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA="$ROOT/experiment/__data__"
OUT="$DATA/whiten_linear"
LOG="$OUT/queue.out"
PY="$ROOT/experiment/mujoco_playground/.venv/bin/python"
TRAIN="$ROOT/experiment/rl/directed_locomotion_ppo_jax.py"
SEEDS="${SEEDS_WH:-0 1 2}"
NS="${NS_WH:-1 4 8}"
mkdir -p "$OUT/_logs"

for s in $SEEDS; do
    for n in $NS; do
        tag="insect_n_n${n}_w16_d0_whiten_seed${s}"
        done_run=0
        for d in "$OUT/$tag"-*/; do [[ -s "$d/training_history.json" ]] && done_run=1; done
        if (( done_run )); then echo "----- $tag done, skipping" | tee -a "$LOG"; continue; fi
        if ! "$PY" -c "import jax; assert jax.devices()[0].platform == 'gpu'" >/dev/null 2>&1; then
            echo "!!!!! GPU unavailable ($(date '+%F %H:%M:%S')) — stopping; rerun to resume" | tee -a "$LOG"; exit 1
        fi
        echo "===== $tag ($(date '+%F %H:%M:%S'))" | tee -a "$LOG"
        "$PY" "$TRAIN" --morphology insect_n --n-pairs "$n" \
            --hidden-width 16 --n-hidden-layers 0 --value-hidden-layer-sizes 256,256,256 \
            --fov-deg 360 --num-envs 2048 --num-timesteps 200000000 --num-evals 34 \
            --seed "$s" --obs-whiten "$DATA/whitening/whiten_n${n}.npz" \
            --outdir "$OUT" > "$OUT/_logs/$tag.log" 2>&1
        rc=$?
        grep -E "^\[ *[0-9]+\]" "$OUT/_logs/$tag.log" | tail -1 | tee -a "$LOG"
        (( rc != 0 )) && echo "!!!!! $tag FAILED (exit $rc)" | tee -a "$LOG"
    done
done
echo "whiten queue complete ($(date '+%F %H:%M:%S'))" | tee -a "$LOG"
