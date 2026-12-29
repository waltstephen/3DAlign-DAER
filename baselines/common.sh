# Sourced by every baseline driver: paths (overridable environment variables), output directory, clone / download
# and environment helpers. Third-party code is cloned at pinned commits into $REPOS, third-party weights go to
# $DAER_MODELS/baselines, third-party Python environments to $DAER_WORK/envs/<name>.
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DAER_DATA=$(realpath -m "${DAER_DATA:-$ROOT/data}")
DAER_MODELS=$(realpath -m "${DAER_MODELS:-$ROOT/models}")
DAER_RESULTS=$(realpath -m "${DAER_RESULTS:-$ROOT/results}")
DAER_WORK=$(realpath -m "${DAER_WORK:-$ROOT/work}")
export DAER_DATA DAER_MODELS DAER_RESULTS DAER_WORK
PY=${PYTHON:-python}                          # main environment (requirements.txt)
ENVS=$DAER_WORK/envs
REPOS=$DAER_WORK/baselines/repos
BW=$DAER_MODELS/baselines
TEST_SETS=${TEST_SETS:-$DAER_DATA/test_datasets}           # Uni3D test sets (scripts/download_eval_data.sh)
T2S_DIR=${T2S_DIR:-$DAER_DATA/text2shape/shapenet}           # text2shape-data shapenet dir (+ models/encoders)
T2S_CSV=${T2S_CSV:-$DAER_DATA/text2shape/captions.tablechair.csv}
P2W_NPZ=${P2W_NPZ:-$DAER_DATA/text2shape/p2w.test.npz}       # Parts2Words clouds of the Text2Shape test shapes
P2W_DATA=${P2W_DATA:-$DAER_DATA/text2shape/parts2words}      # Parts2Words data release (shapenetv2_level_1.pkl ...)
CORPUS=${CORPUS:-$DAER_DATA/corpus}                           # packed corpus root with the retrieval_1m splits
UNI3D_CFG=$ROOT/configs/daer.yaml
TEXT_TOWER=model.text_encoder_kwargs.weights=$DAER_MODELS/eva02_e14p/open_clip_model.safetensors
export PYTHONPATH=$ROOT/src${PYTHONPATH:+:$PYTHONPATH}
mkdir -p "$ENVS" "$REPOS" "$BW"

log() { echo "[baselines/$(basename "$(dirname "$0")") $(date -u +%H:%M:%S)] $*"; }

clone_at() {  # clone_at <github owner/repo> <commit> <dir>
  [ -d "$3/.git" ] || git clone -q "https://github.com/$1.git" "$3"
  git -C "$3" checkout -q "$2"
}

fetch() {  # fetch <url> <file>
  [ -s "$2" ] && return 0
  mkdir -p "$(dirname "$2")"
  curl -sSfL --retry 5 -C - -o "$2.part" "$1" && mv "$2.part" "$2"
}

hf_file() {  # hf_file <repo id> <path in repo> <file> [model|dataset]
  local pre=""
  [ "${4:-model}" = dataset ] && pre=datasets/
  fetch "https://huggingface.co/$pre$1/resolve/main/$2" "$3"
}

gdrive_file() {  # gdrive_file <Google Drive file id> <file>
  fetch "https://drive.usercontent.google.com/download?id=$1&export=download&confirm=t" "$2"
}

layered_venv() {  # layered_venv <dir> [pip specs...]: venv that falls back to the main environment's site-packages
  local e=$1
  shift
  if [ ! -x "$e/bin/python" ]; then
    "$PY" -m venv "$e"
    "$PY" -c "import site; print(site.getsitepackages()[0])" \
      > "$("$e/bin/python" -c 'import site; print(site.getsitepackages()[0])')/zz_main_env.pth"
  fi
  [ $# -eq 0 ] || "$e/bin/python" -m pip install -q "$@"
}

micromamba() {  # micromamba <args...>: standalone micromamba under $ENVS (conda-forge environments)
  local mm=$ENVS/micromamba/bin/micromamba
  if [ ! -x "$mm" ]; then
    mkdir -p "$ENVS/micromamba"
    curl -sSL --retry 5 https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C "$ENVS/micromamba" bin/micromamba
  fi
  MAMBA_ROOT_PREFIX=$ENVS/micromamba "$mm" "$@"
}

parts2words_env() {  # parts2words_env <dir>: environment of the Parts2Words / SCA3D code (OpenCV EMD, tensorboard_logger)
  [ -e "$1/.ok" ] && return 0
  layered_venv "$1" opencv-python-headless==4.10.0.84 cvxpy rich tensorboard_logger tensorboardX pyyaml \
    protobuf==3.20.3 nltk pandas tqdm "numpy==$("$PY" -c 'import numpy; print(numpy.__version__)')"
  "$1/bin/python" -m pip install -q --no-deps qpth==0.0.18     # imported by Parts2Words' emd_util; pins old numpy
  touch "$1/.ok"
}
