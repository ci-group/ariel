#!/usr/bin/env bash
# Run ON the rented box. Starts one tmux worker per GPU (or several per GPU),
# all running the same queue script. Workers share the run list through
# CLAIM_RUNS=1 (see sweep_directed.sh), so each run is trained exactly once.
#
#   bash experiment/cloud/launch_workers.sh experiment/original_idea/sweep_directed_n357.sh
#   WORKERS_PER_GPU=2 bash experiment/cloud/launch_workers.sh <queue.sh>
#   ON_DONE='runpodctl stop pod $RUNPOD_POD_ID' bash ... <queue.sh>   # stop billing when done
#
# Watch:   tmux ls;  tail -f experiment/__data__/_workers/*.out
# Stop:    tmux kill-server
# Resume:  run this again; finished runs are skipped, stale claims cleared.
#
# Works with queues built on sweep_directed.sh (sweep_directed*.sh,
# sweep_directed_n357.sh). sweep_longleg_upright.sh has no claiming yet:
# run it with one worker.
set -euo pipefail
QUEUE="$(realpath "${1:?usage: launch_workers.sh <queue.sh>}")"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA="$ROOT/experiment/__data__"
WPG="${WORKERS_PER_GPU:-1}"
LOGDIR="$DATA/_workers"
mkdir -p "$LOGDIR"

if tmux ls 2>/dev/null | grep -q '^w[0-9]'; then
    echo "workers already running (tmux ls); kill them first: tmux kill-server" >&2
    exit 1
fi
# No worker is running, so every claim is stale (crash or kill).
find "$DATA" -maxdepth 2 -type d -name _claims -exec rm -rf {} +

NGPU="$(nvidia-smi -L | wc -l)"
sessions=()
for ((g = 0; g < NGPU; g++)); do
    for ((k = 0; k < WPG; k++)); do
        s="w${g}_${k}"
        tmux new -d -s "$s" \
            "cd '$ROOT' && CUDA_VISIBLE_DEVICES=$g CLAIM_RUNS=1 bash '$QUEUE' > '$LOGDIR/$s.out' 2>&1"
        sessions+=("$s")
        sleep 2   # stagger JAX/XLA start-up
    done
done
echo "started ${#sessions[@]} worker(s) on $NGPU GPU(s): ${sessions[*]}"

if [[ -n "${ON_DONE:-}" ]]; then
    tmux new -d -s done_watch "while tmux ls 2>/dev/null | grep -q '^w[0-9]'; do sleep 60; done; echo 'all workers done' >> '$LOGDIR/done.out'; $ON_DONE"
    echo "will run when all workers exit: $ON_DONE"
fi
