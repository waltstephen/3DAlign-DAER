#!/usr/bin/env bash
# Evaluation data, pretrained towers and 3DAlign-DAER checkpoints. Every part is skipped when its files exist, so an
# interrupted download resumes with the same command.
#   [DAER_DATA=data] [DAER_MODELS=models] [PYTHON=python] bash scripts/download_eval_data.sh \
#     [models] [test_datasets] [text2shape] [retrieval_1m] [checkpoints]          (default: all parts)
#
# models         $DAER_MODELS/uni3d/uni3d-{g,b,l}/model.pt                 (HF BAAI/Uni3D modelzoo)
#                $DAER_MODELS/eva02_e14p/open_clip_model.safetensors        (OpenCLIP EVA02-E-14-plus laion2b_s9b_b144k)
# test_datasets  $DAER_DATA/test_datasets/{objaverse_lvis,modelnet40,scanobjectnn}  (HF BAAI/Uni3D data/test_datasets.zip)
# text2shape     $DAER_DATA/text2shape/: text2shape-data (extracted), shapenet -> its ShapeNet split dir
#                (shapenet.json, processed_captions_{train,val,test}.p), captions.tablechair.csv (Text2Shape),
#                p2w_data.zip + parts2words/ (Parts2Words data release), p2w.test.npz (scripts/prepare_p2w_clouds.py);
#                $DAER_DATA/corpus/t2s_{val,test}_ids.txt (scripts/prepare_text2shape.py)
# retrieval_1m   $DAER_DATA/retrieval_1m/gallery_ids.txt (HF dataset YijiaFan/3DAlign-DAER-artifacts)
# checkpoints    checkpoints/{daer.ckpt,ers_reranker.pt}                    (HF YijiaFan/3DAlign-DAER)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
DAER_DATA=$(realpath -m "${DAER_DATA:-$ROOT/data}")
DAER_MODELS=$(realpath -m "${DAER_MODELS:-$ROOT/models}")
export DAER_DATA DAER_MODELS
PY=${PYTHON:-python}
HF=https://huggingface.co
UNI3D_DATA=$HF/BAAI/Uni3D/resolve/main/data
PARTS=${*:-"models test_datasets text2shape retrieval_1m checkpoints"}
want() { [[ " $PARTS " == *" $1 "* ]]; }
log() { echo "[download $(date -u +%H:%M:%S)] $*"; }

fetch() {  # fetch <url> <file>: resumable download, the file appears only when complete
  [ -s "$2" ] && return 0
  mkdir -p "$(dirname "$2")"
  log "$1"
  curl -sSfL -C - --retry 8 --retry-delay 10 --retry-all-errors -o "$2.part" "$1"
  mv "$2.part" "$2"
}

unzip_to() {  # unzip_to <zip> <dir>
  mkdir -p "$2"
  "$PY" -c "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$1" "$2"
}

if want models; then
  for m in g b l; do
    fetch "$HF/BAAI/Uni3D/resolve/main/modelzoo/uni3d-$m/model.pt" "$DAER_MODELS/uni3d/uni3d-$m/model.pt"
  done
  for f in open_clip_model.safetensors open_clip_config.json; do
    fetch "$HF/timm/eva02_enormous_patch14_plus_clip_224.laion2b_s9b_b144k/resolve/main/$f" \
      "$DAER_MODELS/eva02_e14p/$f"
  done
fi

if want test_datasets && [ ! -e "$DAER_DATA/test_datasets/objaverse_lvis/lvis_testset.txt" ]; then
  Z=$DAER_DATA/test_datasets.zip
  fetch "$UNI3D_DATA/test_datasets.zip" "$Z"
  rm -rf "$DAER_DATA/test_datasets" "$DAER_DATA/.test_datasets"
  unzip_to "$Z" "$DAER_DATA/.test_datasets"                 # the archive holds uni3d_data/ (+ __MACOSX/)
  mv "$DAER_DATA/.test_datasets/uni3d_data" "$DAER_DATA/test_datasets"
  rm -rf "$DAER_DATA/.test_datasets" "$Z"
fi

if want text2shape; then
  T=$DAER_DATA/text2shape
  fetch https://text2shape.stanford.edu/dataset/captions.tablechair.csv "$T/captions.tablechair.csv"
  if [ ! -e "$T/.text2shape-data" ]; then
    fetch https://text2shape.stanford.edu/dataset/text2shape-data.zip "$T/text2shape-data.zip"
    unzip_to "$T/text2shape-data.zip" "$T"
    rm "$T/text2shape-data.zip"
    touch "$T/.text2shape-data"
  fi
  if [ ! -e "$T/shapenet/processed_captions_test.p" ]; then
    # the archive holds a ShapeNet and a primitives dataset with the same file names: take the ShapeNet one
    P=$(dirname "$(find "$T" -path "$T/parts2words" -prune -o -path '*/shapenet/*' \
      -name processed_captions_test.p -print | head -1)")
    SJ=$(find "$P" -maxdepth 1 -name shapenet.json | head -1)
    [ -n "$SJ" ] || SJ=$(find "$T" -path "$T/parts2words" -prune -o -name shapenet.json -print | head -1)
    [ "$(dirname "$SJ")" = "$P" ] || ln -sfn "$SJ" "$P/shapenet.json"
    ln -sfn "${P#"$T"/}" "$T/shapenet"
    log "Text2Shape split dir: $P"
  fi
  if [ ! -e "$T/parts2words/shapenetv2_level_1.pkl" ]; then
    # Parts2Words data release (Google Drive file of the Parts2Words repository README)
    fetch "https://drive.usercontent.google.com/download?id=11uSuGUxV7WSM3Cogh4tZmt37ZPYCffVE&export=download&confirm=t" \
      "$T/p2w_data.zip"
    unzip_to "$T/p2w_data.zip" "$T/parts2words"
  fi
  [ -e "$T/p2w.test.npz" ] || "$PY" scripts/prepare_p2w_clouds.py
  [ -e "$DAER_DATA/corpus/t2s_val_ids.txt" ] && [ -e "$DAER_DATA/corpus/t2s_test_ids.txt" ] \
    || "$PY" scripts/prepare_text2shape.py
fi

if want retrieval_1m; then
  fetch "$HF/datasets/YijiaFan/3DAlign-DAER-artifacts/resolve/main/retrieval_1m/gallery_ids.txt" \
    "$DAER_DATA/retrieval_1m/gallery_ids.txt"
fi

if want checkpoints; then
  for f in daer.ckpt ers_reranker.pt; do
    fetch "$HF/YijiaFan/3DAlign-DAER/resolve/main/$f" "$ROOT/checkpoints/$f"
  done
fi
log "done: DAER_DATA=$DAER_DATA DAER_MODELS=$DAER_MODELS"
