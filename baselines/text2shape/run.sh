#!/usr/bin/env bash
# Text2Shape (Chen et al. 2018) on Text2Shape retrieval (Table 2): the LBA encoder checkpoint shipped in
# text2shape-data.zip (shapenet/models/encoders/model.ckpt-7500, trained on Text2Shape train) with the official
# TensorFlow 1 code, on the coloured 32^3 voxels of the test shapes and their raw captions. CPU only.
#   bash baselines/text2shape/run.sh [setup] [inputs] [embed] [score]
# -> $DAER_RESULTS/baselines/text2shape/text2shape/
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common.sh"
E=$ENVS/tf115
REPO=$REPOS/text2shape
T2S_COMMIT=2f62ebc15587f171758c71e3daf0235d7380df41
WK=$DAER_WORK/baselines/text2shape
VOX=$WK/nrrd_256_filter_div_32_solid
CKPT=$T2S_DIR/models/encoders/model.ckpt-7500
O=$DAER_RESULTS/baselines/text2shape/text2shape
mkdir -p "$WK"

setup() {
  if ! "$E/bin/python" -c "import tensorflow, nrrd, easydict, yaml" 2>/dev/null; then
    # TensorFlow 1.15 wheels exist for Python <= 3.7
    micromamba create -q -y -p "$E" -c conda-forge python=3.7 pip
    "$E/bin/python" -m pip install -q tensorflow==1.15.5 numpy==1.18.5 protobuf==3.20.3 pynrrd==0.4.3 \
      easydict==1.10 pyyaml==5.4.1
  fi
  clone_at kchen92/text2shape $T2S_COMMIT "$REPO"
  if [ ! -d "$VOX" ]; then
    fetch http://text2shape.stanford.edu/dataset/shapenet/nrrd_256_filter_div_32_solid.zip "$WK/voxels.zip"
    "$PY" -m zipfile -e "$WK/voxels.zip" "$WK" && rm -f "$WK/voxels.zip"
  fi
  log "setup done: $(ls "$VOX" | wc -l) voxel dirs"
}

cd "$ROOT"
for st in ${*:-setup inputs embed score}; do
  log "$st"
  case $st in
    setup) setup ;;
    inputs)
      "$PY" "$HERE/protocol.py" inputs --t2s-dir "$T2S_DIR" --csv "$T2S_CSV" --clouds "$P2W_NPZ" --out "$WK/inputs.npz" ;;
    embed)
      CUDA_VISIBLE_DEVICES= "$E/bin/python" "$HERE/embed.py" --repo "$REPO" --ckpt "$CKPT" --inputs "$WK/inputs.npz" \
        --data-dir "$T2S_DIR" --voxel-dir "$VOX" --csv "$T2S_CSV" --out-dir "$WK/emb" \
        --check-pickle "$T2S_DIR/shapenet-embeddings/text_embeddings_test.p" ;;
    score)
      "$PY" "$HERE/protocol.py" score --inputs "$WK/inputs.npz" --emb "$WK/emb" --out-dir "$O" ;;
    *) echo "unknown stage $st" >&2; exit 2 ;;
  esac
done
