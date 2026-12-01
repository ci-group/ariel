#!/usr/bin/env bash
# Run ON the rented box, once per fresh container. Builds the same
# mujoco_playground venv as locally (Py3.12, mujoco/mjx/warp 3.15, jax cuda12)
# from the lockfile, then checks that JAX sees every GPU.
#
#   bash /workspace/ariel/experiment/cloud/setup_remote.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# tmux for the workers; EGL/GL for the end-of-run rollout.mp4. If EGL still
# fails (container started without the "graphics" driver capability), the
# training script catches it and only the video is skipped.
if command -v apt-get >/dev/null; then
    apt-get update -qq
    apt-get install -y -qq tmux git curl libegl1 libgl1 libglvnd0 >/dev/null
fi

if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

cd "$ROOT/experiment/mujoco_playground"
uv venv --python 3.12 --allow-existing
uv sync --frozen --extra cuda

nvidia-smi --query-gpu=index,name,memory.total --format=csv
.venv/bin/python - <<'EOF'
import jax
devs = jax.devices()
print("jax devices:", devs)
assert devs[0].platform == "gpu", "JAX did not find a GPU"
EOF
echo "setup ok"
