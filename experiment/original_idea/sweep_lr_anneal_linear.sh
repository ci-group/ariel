#!/usr/bin/env bash
# How close does an annealed learning rate get linear policies to convergence?
#
# Linear policy (w16 d0), insect_n n ∈ {1,4,8}, seeds 0-2, critic 256x3,
# fov 360, 2048 envs (same as the 200M grid) except the LR.
#
#   cont/     Continue from the 200M point of the existing constant-LR runs
#             for 100M more steps:
#               lin0  LR 3e-4 -> 0 linearly
#               const LR 3e-4 (control: same restart, Adam reset included)
#             Parents: n1/n4 = 200M snapshot of directed_capacity_sweep_linear300M
#             (those runs also continue at constant LR to 337M without a
#             restart, a second control); n8 = final params of the 200M grid.
#   scratch/  200M from scratch with LR 3e-4 -> 0 linearly. Control: the
#             constant-LR 200M grid itself.
#
# Seed-major, cont before scratch. Laptop estimate ~3.5 h per seed, ~11 h total
# (most informative part, cont seed 0, done after ~1.2 h).
# Resumable (finished runs skipped). Stop: tmux kill-session -t lranneal
#
#   tmux new -d -s lranneal 'bash experiment/original_idea/sweep_lr_anneal_linear.sh'

set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA="$ROOT/experiment/__data__"
OUT="$DATA/lr_anneal_linear"
LOG="$OUT/queue.out"
PY="$ROOT/experiment/mujoco_playground/.venv/bin/python"
TRAIN="$ROOT/experiment/rl/directed_locomotion_ppo_jax.py"
EXTRACT="$ROOT/experiment/original_idea/extract_snapshot.py"
SEEDS="${SEEDS_LR:-0 1 2}"
NS="${NS_LR:-1 4 8}"
mkdir -p "$OUT/_logs" "$OUT/_parents"

COMMON=(--morphology insect_n --hidden-width 16 --n-hidden-layers 0
        --value-hidden-layer-sizes 256,256,256 --fov-deg 360 --num-envs 2048)

finished() {  # $1 = run-dir glob prefix
    local d; for d in $1-*/; do [[ -s "$d/training_history.json" ]] && return 0; done; return 1
}

parent_of() {  # $1=n $2=seed -> prints params.pkl path of the 200M parent
    local n=$1 s=$2 src d
    if [[ $n == 8 ]]; then
        for d in "$DATA"/directed_capacity_sweep_200M/insect_n_n8_w16_d0_seed${s}-*/; do
            [[ -s "$d/params.pkl" ]] && src="$d"; done
        echo "${src}params.pkl"; return
    fi
    local pdir="$OUT/_parents/n${n}_seed${s}_200M"
    if [[ ! -s "$pdir/params.pkl" ]]; then
        for d in "$DATA"/directed_capacity_sweep_linear300M/insect_n_n${n}_w16_d0_seed${s}-*/; do
            [[ -s "$d/params_snapshots.pkl" ]] && src="$d"; done
        "$PY" "$EXTRACT" "$src" "$pdir" --step 200000000 >> "$LOG" 2>&1
    fi
    echo "$pdir/params.pkl"
}

run() {  # $1=label $2=outdir $3=tag-glob, rest = extra args
    local label=$1 od=$2 tagglob=$3; shift 3
    if finished "$od/$tagglob"; then echo "----- $label done, skipping" | tee -a "$LOG"; return; fi
    if ! "$PY" -c "import jax; assert jax.devices()[0].platform == 'gpu'" >/dev/null 2>&1; then
        echo "!!!!! GPU unavailable ($(date '+%F %H:%M:%S')) — stopping; rerun to resume" | tee -a "$LOG"; exit 1
    fi
    echo "===== $label ($(date '+%F %H:%M:%S'))" | tee -a "$LOG"
    "$PY" "$TRAIN" "${COMMON[@]}" --outdir "$od" "$@" > "$OUT/_logs/$label.log" 2>&1
    local rc=$?
    grep -E "^\[ *[0-9]+\]" "$OUT/_logs/$label.log" | tail -1 | tee -a "$LOG"
    (( rc != 0 )) && echo "!!!!! $label FAILED (exit $rc)" | tee -a "$LOG"
}

for s in $SEEDS; do
    for n in $NS; do
        p="$(parent_of "$n" "$s")"
        run "cont_n${n}_lin0_seed${s}" "$OUT/cont" "insect_n_n${n}_w16_d0_lin0_seed${s}" \
            --n-pairs "$n" --seed "$s" --restore-params "$p" \
            --num-timesteps 100000000 --num-evals 17 --lr-schedule linear
        run "cont_n${n}_const_seed${s}" "$OUT/cont" "insect_n_n${n}_w16_d0_seed${s}" \
            --n-pairs "$n" --seed "$s" --restore-params "$p" \
            --num-timesteps 100000000 --num-evals 17
    done
    for n in $NS; do
        run "scratch_n${n}_lin0_seed${s}" "$OUT/scratch" "insect_n_n${n}_w16_d0_lin0_seed${s}" \
            --n-pairs "$n" --seed "$s" \
            --num-timesteps 200000000 --num-evals 34 --lr-schedule linear
    done
done
echo "lr anneal queue complete ($(date '+%F %H:%M:%S'))" | tee -a "$LOG"
