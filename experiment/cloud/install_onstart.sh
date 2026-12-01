#!/usr/bin/env bash
# Run ON a Vast.ai instance (after setup_remote.sh) to make a queue survive
# interruptible-mode pauses. Vast runs /root/onstart.sh on every container
# start; when an outbid instance resumes, that relaunches the workers.
# Finished runs are skipped and stale claims cleared (launch_workers.sh), so
# only the run(s) in progress at the interruption are lost and redone.
#
#   bash experiment/cloud/install_onstart.sh experiment/original_idea/sweep_directed_depth30.sh
#   WORKERS_PER_GPU=2 bash experiment/cloud/install_onstart.sh <queue.sh>
#
# Test once before trusting it: `vastai stop instance <id>`, then start it again
# and check `tmux ls` shows workers.
set -euo pipefail
QUEUE="$(realpath "${1:?usage: install_onstart.sh <queue.sh>}")"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

cat > /root/onstart.sh <<EOF
#!/usr/bin/env bash
# Written by experiment/cloud/install_onstart.sh
export PATH="\$HOME/.local/bin:\$PATH"
cd "$ROOT"
echo "onstart \$(date '+%F %H:%M:%S')" >> "$ROOT/experiment/__data__/onstart.log"
WORKERS_PER_GPU=${WORKERS_PER_GPU:-1} bash experiment/cloud/launch_workers.sh "$QUEUE" \\
    >> "$ROOT/experiment/__data__/onstart.log" 2>&1
EOF
chmod +x /root/onstart.sh
echo "installed /root/onstart.sh for $QUEUE; starting it now"
bash /root/onstart.sh
tail -3 "$ROOT/experiment/__data__/onstart.log"
