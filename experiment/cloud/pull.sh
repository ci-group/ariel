#!/usr/bin/env bash
# Copy results from the rented box into the local experiment/__data__.
# Run dirs are timestamped, so they merge with local runs without clashes,
# and the plot scripts pick them up as usual. Safe to run while training.
#
#   bash experiment/cloud/pull.sh root@1.2.3.4 22022
set -euo pipefail
HOST="${1:?usage: pull.sh user@host [port]}"
PORT="${2:-22}"
REMOTE_DIR="${REMOTE_DIR:-/workspace/ariel}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

DATA="$ROOT/experiment/__data__"

# Run dirs and per-run logs. Top-level queue logs (n357_sweep.out, ...) and
# worker logs are left out here so they don't overwrite the local ones.
rsync -az --info=stats1 -e "ssh -p $PORT" \
    --exclude '_claims/' --exclude '/_workers/' --exclude '/*.out' \
    "$HOST:$REMOTE_DIR/experiment/__data__/" "$DATA/"
# Remote queue + worker logs go to their own folder.
mkdir -p "$DATA/_remote_logs"
rsync -az -e "ssh -p $PORT" --include '/*.out' --include '/_workers/***' --exclude '*' \
    "$HOST:$REMOTE_DIR/experiment/__data__/" "$DATA/_remote_logs/"
echo "pulled into $DATA (remote logs in $DATA/_remote_logs)"
