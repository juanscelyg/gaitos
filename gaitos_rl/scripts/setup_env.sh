#!/usr/bin/env bash
# Creates the training environment of gaitos_rl inside the workspace (no sudo, nothing in $HOME):
#   <ws>/.venvs/uv-bootstrap   a venv of the system Python with uv
#   <ws>/.venvs/python         the Python 3.12 that uv downloads (the system one is 3.14, too new for jax)
#   <ws>/.venvs/cache          uv cache
#   <ws>/.venvs/gaitos_rl      the training venv, with gaitos_rl installed editable
# Usage: src/gaitos/gaitos_rl/scripts/setup_env.sh [--cpu]
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ws="${GAITOS_RL_WS:-$(cd "$here/../../.." && pwd)}"
venvs="$ws/.venvs"
export UV_PYTHON_INSTALL_DIR="$venvs/python" UV_CACHE_DIR="$venvs/cache"

if [ ! -x "$venvs/uv-bootstrap/bin/uv" ]; then
  python3 -m venv "$venvs/uv-bootstrap"
  "$venvs/uv-bootstrap/bin/pip" install -q uv
fi
uv="$venvs/uv-bootstrap/bin/uv"
"$uv" venv --python 3.12 "$venvs/gaitos_rl"
if [ "${1:-}" = "--cpu" ]; then
  "$uv" pip install --python "$venvs/gaitos_rl/bin/python" "jax>=0.8,<0.9"
  "$uv" pip install --python "$venvs/gaitos_rl/bin/python" -e "$here[test]" --no-deps
  "$uv" pip install --python "$venvs/gaitos_rl/bin/python" brax==0.14.2 mujoco==3.5.0 mujoco-mjx==3.5.0 onnx onnxruntime pyyaml numpy pytest
else
  "$uv" pip install --python "$venvs/gaitos_rl/bin/python" -e "$here[test]"
fi
"$venvs/gaitos_rl/bin/python" -c "import jax; print('jax', jax.__version__, jax.devices())"
echo "Listo: $venvs/gaitos_rl/bin/python -m gaitos_rl.train ... (con install/setup.bash cargado)"
