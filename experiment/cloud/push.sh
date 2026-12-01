#!/usr/bin/env bash
# Copy the code (not results, not venvs) to a rented GPU box.
#
#   bash experiment/cloud/push.sh root@1.2.3.4 22022
#
# Uses rsync over ssh, so re-running only sends what changed. Results already
# on the remote are never deleted (no --delete). REMOTE_DIR defaults to
# /workspace/ariel (the persistent volume on RunPod and most Vast images).
set -euo pipefail
HOST="${1:?usage: push.sh user@host [port]}"
PORT="${2:-22}"
REMOTE_DIR="${REMOTE_DIR:-/workspace/ariel}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SSH="ssh -p $PORT -o StrictHostKeyChecking=accept-new"

# Fresh containers often lack rsync.
$SSH "$HOST" "command -v rsync >/dev/null || (apt-get update -qq && apt-get install -y -qq rsync)"

rsync -az --info=stats1 -e "$SSH" \
    --exclude '.git/' --exclude '.venv/' --exclude '__data__/' \
    --exclude '__pycache__/' --exclude '.claude/' --exclude '.typings/' \
    --exclude '__plots*/' --exclude '*.pdf' --exclude 'docs/' \
    --exclude 'experiment/mujoco_playground/mujoco_playground/external_deps/' \
    "$ROOT/" "$HOST:$REMOTE_DIR/"

# Tell the remote which runs are already finished locally: the queues skip a
# run whose dir holds a non-empty training_history.json, so send only those
# files (a few KB each) instead of the GBs of params/videos.
rsync -az -e "$SSH" --prune-empty-dirs \
    --include '*/' --include 'training_history.json' --exclude '*' \
    "$ROOT/experiment/__data__/" "$HOST:$REMOTE_DIR/experiment/__data__/"

echo "pushed to $HOST:$REMOTE_DIR"
echo "next: $SSH $HOST 'bash $REMOTE_DIR/experiment/cloud/setup_remote.sh'"
