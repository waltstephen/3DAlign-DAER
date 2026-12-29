#!/usr/bin/env bash
# Evaluation of one model on every benchmark:
#   zeroshot      zero-shot classification on Objaverse-LVIS / ModelNet40 / ScanObjectNN   (scripts/eval_zeroshot.py)
#   fewshot       few-shot linear probe on the Objaverse-LVIS embeddings of zeroshot         (scripts/eval_fewshot.py)
#   text2shape    Text2Shape retrieval, Parts2Words test clouds, raw captions             (scripts/eval_text2shape.py)
#   retrieval_1m  1M-object text-to-3D retrieval with ERS                                 (scripts/eval_retrieval_1m.sh)
#
#   TAG=daer CKPT=checkpoints/daer.ckpt [GPUS=0,1,2,3] [STEPS="zeroshot fewshot text2shape retrieval_1m"] \
#     [CONFIG=configs/daer.yaml] bash scripts/eval_all.sh [config overrides]
#   TAG=uni3d_g CKPT=- GPUS=0 bash scripts/eval_all.sh
#
# CKPT - = the Uni3D-g point tower and EVA02-E-14-plus text tower of CONFIG without 3DAlign-DAER training; a
# 3DAlign-DAER checkpoint brings its DAP pooling layout (hyper_parameters.dap). GPUS: comma list of GPU ids;
# zeroshot and the retrieval_1m embedding passes use all of them, fewshot and text2shape the first. CONFIG and the
# trailing key=value overrides apply to zeroshot and text2shape; retrieval_1m embeds with configs/daer.yaml.
# Precision: fp32 with TF32 matmuls (batch 32) for zeroshot and text2shape; retrieval_1m as scripts/eval_retrieval_1m.sh
# (bf16 autocast for the gallery points of a checkpoint).
# Env: DAER_DATA, DAER_MODELS, DAER_RESULTS, DAER_WORK (src/daer/paths.py), PYTHON (default python), PORT, OUT.
#
# Outputs in OUT (default $DAER_RESULTS/test/$TAG):
#   zeroshot/zeroshot.json, zeroshot/<set>.top5.npy, zeroshot/<set>.labels.npy
#   fewshot/fewshot.json
#   text2shape/text2shape.json, text2shape/rankings.npz, text2shape/shape_ids.txt
#   retrieval_1m/retrieval_1m.json, retrieval_1m/rankings_{knn,hub,ers}.npz
# Embeddings in $DAER_WORK/emb/$TAG/{zeroshot,text2shape,retrieval_1m}. A step whose output exists is skipped, so an
# interrupted evaluation resumes with the same command.
set -euo pipefail
TAG=${TAG:?TAG}
CKPT=${CKPT:?CKPT (checkpoint path, or - for the Uni3D-g towers)}
GPUS=${GPUS:-0,1,2,3}
STEPS=${STEPS:-"zeroshot fewshot text2shape retrieval_1m"}
CONFIG=${CONFIG:-configs/daer.yaml}
CODE=$(cd "$(dirname "$0")/.." && pwd)
cd "$CODE"
PY=${PYTHON:-python}
RESULTS=${DAER_RESULTS:-$CODE/results}
WORK=${DAER_WORK:-$CODE/work}
OUT=${OUT:-$RESULTS/test/$TAG}
EMB=$WORK/emb/$TAG
CK=()
if [ "$CKPT" != - ]; then
  [ -e "$CKPT" ] || { echo "[eval_all] no checkpoint $CKPT" >&2; exit 2; }
  CK=(--ckpt "$CKPT")
fi
NG=$(echo "$GPUS" | tr ',' '\n' | wc -l)
GPU0=${GPUS%%,*}
log() { echo "[eval_all $TAG $(date -u +%H:%M:%S)] $*"; }
# pending <step> <output>: step requested and its output not written yet
pending() {
  [[ " $STEPS " == *" $1 "* ]] || return 1
  [ -e "$2" ] || return 0
  log "skip $1 ($2 exists)"
  return 1
}
mkdir -p "$OUT"

if pending zeroshot "$OUT/zeroshot/zeroshot.json"; then
  log "zeroshot"
  CUDA_VISIBLE_DEVICES=$GPUS "$PY" -m torch.distributed.run --nproc-per-node "$NG" --master-port "${PORT:-29620}" \
    scripts/eval_zeroshot.py --config "$CONFIG" "${CK[@]}" --out-dir "$OUT/zeroshot" --emb-dir "$EMB/zeroshot" "$@"
fi

if pending fewshot "$OUT/fewshot/fewshot.json"; then
  [ -e "$EMB/zeroshot/lvis.npy" ] || { log "fewshot needs $EMB/zeroshot/lvis.npy (step zeroshot)"; exit 1; }
  log "fewshot"
  CUDA_VISIBLE_DEVICES=$GPU0 "$PY" scripts/eval_fewshot.py --emb "$EMB/zeroshot/lvis.npy" \
    --labels "$OUT/zeroshot/lvis.labels.npy" --out "$OUT/fewshot/fewshot.json"
fi

if pending text2shape "$OUT/text2shape/text2shape.json"; then
  log "text2shape"
  CUDA_VISIBLE_DEVICES=$GPU0 "$PY" scripts/eval_text2shape.py --config "$CONFIG" "${CK[@]}" \
    --out-dir "$OUT/text2shape" --emb-dir "$EMB/text2shape" "$@"
fi

# retrieval_1m.json gains one row per stage; the ERS rankings are written last
if pending retrieval_1m "$OUT/retrieval_1m/rankings_ers.npz"; then
  log "retrieval_1m"
  TAG=$TAG CKPT=$CKPT OUT=$OUT GPU=$GPUS PYTHON=$PY bash scripts/eval_retrieval_1m.sh
fi
log "done -> $OUT"
