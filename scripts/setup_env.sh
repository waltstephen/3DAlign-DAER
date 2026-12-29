#!/usr/bin/env bash
# Python environment of the repository: a virtual environment with torch, requirements.txt and the daer package
# (editable install). Safe to run again: an existing environment is reused and only missing packages are installed.
#   [VENV=.venv] [PYTHON=python3] [TORCH_INDEX=https://download.pytorch.org/whl/cu126] [ANN=1] bash scripts/setup_env.sh
#   source .venv/bin/activate
# torch 2.7.1 / torchvision 0.22.1 (CUDA 12.6 wheels; set TORCH_INDEX for another CUDA version or
# https://download.pytorch.org/whl/cpu for a CPU-only install). ANN=1 also installs the packages of the approximate
# nearest-neighbour rows of the 1M-object retrieval benchmark (FAISS-IVF / FAISS-HNSW / DiskANN): the `ann` extra of
# setup.py, faiss-cpu 1.8.0 + diskannpy 0.7.0 + numpy<2 (diskannpy 0.7.0 is built against numpy 1.x).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
VENV=${VENV:-$ROOT/.venv}
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}
[ -x "$VENV/bin/python" ] || "${PYTHON:-python3}" -m venv "$VENV"
PIP=("$VENV/bin/python" -m pip install)
"${PIP[@]}" --upgrade pip setuptools wheel
"${PIP[@]}" torch==2.7.1 torchvision==0.22.1 --index-url "$TORCH_INDEX"
"${PIP[@]}" -r "$ROOT/requirements.txt" -e "$ROOT"
if [ "${ANN:-0}" = 1 ]; then
  "${PIP[@]}" -e "$ROOT[ann]"
fi
"$VENV/bin/python" -c "import torch, timm, open_clip, pytorch_lightning, daer; print('torch', torch.__version__, \
'cuda', torch.cuda.is_available(), 'timm', timm.__version__, 'open_clip', open_clip.__version__)"
echo "[setup_env] ready: source $VENV/bin/activate"
