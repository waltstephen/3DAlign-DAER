#!/usr/bin/env bash
# 1M-object text-to-3D retrieval (retrieval_1m) of one model: embeddings -> exact KNN (row knn) -> hub offsets ->
# exact search on s1 = cos - 0.8 h(o) (row hub) -> ERS (row ers: shortlist K 200 by s1, cross-modal re-ranker,
# fused score rr - 10 (cos - s1) + 100 s1). Called by scripts/eval_all.sh; standalone:
#   TAG=daer CKPT=checkpoints/daer.ckpt OUT=results/test/daer GPU=0 bash scripts/eval_retrieval_1m.sh
#   TAG=uni3d_g CKPT=- OUT=results/test/uni3d_g GPU=0 bash scripts/eval_retrieval_1m.sh
# Env: TAG, CKPT (checkpoint, or - for the public Uni3D-g tower; only read when the embeddings are computed), OUT,
# GPU (one id or a comma list: the embedding and token-cache passes use every listed GPU); optional RERANKER (default
# checkpoints/ers_reranker.pt), HUB_COEF (0.8), AMP (bf16 autocast for the gallery points; default 1 for a
# checkpoint, 0 for the Uni3D-g tower), PORT, PYTHON, DAER_DATA / DAER_MODELS / DAER_WORK (daer.paths).
# Splits in $DAER_DATA/corpus (scripts/build_retrieval_1m_splits.py): retrieval_1m_gallery and retrieval_1m_query,
# either from the shipped files $DAER_DATA/retrieval_1m/{gallery_ids,query_ids,query_captions}.txt over packed
# gallery clouds (--from-files) or from the training corpus (also ers_pool, the caption bank of the hub offsets).
# Steps whose outputs exist are skipped. A model directory $DAER_WORK/emb/$TAG/retrieval_1m that already holds
# gallery.points.npy, gallery.labels.npy, query.texts.npy, query.labels.npy and gallery.hub_lse56.npy (e.g. the
# shipped embeddings) skips the embedding, caption-bank and hub-offset steps; then only the Uni3D-g token cache of
# the gallery ($DAER_WORK/retrieval_1m/cache/retrieval_1m_gallery.*, ~270 GB, needs the packed gallery clouds) and
# the scoring steps run.
# Outputs: $OUT/retrieval_1m/retrieval_1m.json (rows knn, hub, ers) + rankings_{knn,hub,ers}.npz.
set -euo pipefail
TAG=${TAG:?TAG}; OUT=${OUT:?OUT}; GPU=${GPU:?GPU}; CKPT=${CKPT:-}
CODE=$(cd "$(dirname "$0")/.." && pwd)
PY=${PYTHON:-python}
R1M=${DAER_WORK:-$CODE/work}/retrieval_1m
EMB=${DAER_WORK:-$CODE/work}/emb/$TAG/retrieval_1m
RES=$OUT/retrieval_1m
RERANKER=${RERANKER:-$CODE/checkpoints/ers_reranker.pt}
HUB_COEF=${HUB_COEF:-0.8}
export CUDA_VISIBLE_DEVICES=$GPU
NG=$(echo "$GPU" | tr ',' '\n' | wc -l)
TR=("$PY" -m torch.distributed.run --nproc-per-node "$NG" --master-port "${PORT:-29610}")
log() { echo "[retrieval_1m $TAG $(date -u +%H:%M:%S)] $*"; }
mkdir -p "$EMB" "$RES" "$R1M"

if [ ! -e "$EMB/gallery.points.npy" ] || [ ! -e "$EMB/query.texts.npy" ]; then
  CKPT=${CKPT:?CKPT is needed to compute the embeddings}
  AMP=${AMP:-$([ "$CKPT" = - ] && echo 0 || echo 1)}
  log "embeddings (AMP=$AMP)"
  "${TR[@]}" "$CODE/scripts/embed_retrieval_1m.py" --ckpt "$CKPT" --out-dir "$EMB" $([ "$AMP" = 1 ] && echo --amp)
fi
[ -e "$RES/rankings_knn.npz" ] || { log "exact KNN"; "$PY" "$CODE/scripts/retrieval_1m.py" knn --emb-dir "$EMB" \
  --out-dir "$RES"; }
if [ ! -e "$EMB/gallery.hub_lse56.npy" ]; then
  if [ ! -e "$R1M/ers_pool.texts.npy" ]; then
    log "caption bank (ers_pool)"
    "${TR[@]}" "$CODE/scripts/embed_captions.py" --split ers_pool --out "$R1M/ers_pool"
  fi
  "$PY" "$CODE/scripts/hub_offsets.py" --emb-dir "$EMB" --bank "$R1M/ers_pool.texts.npy"
fi
[ -e "$RES/rankings_hub.npz" ] || { log "exact search with hub offsets"; "$PY" "$CODE/scripts/retrieval_1m.py" knn \
  --emb-dir "$EMB" --hub-coef "$HUB_COEF" --out-dir "$RES"; }
if [ ! -e "$R1M/cache/retrieval_1m_gallery.DONE" ]; then
  log "Uni3D-g token cache of the gallery"
  "${TR[@]}" "$CODE/scripts/cache_tokens.py" --split retrieval_1m_gallery --out-dir "$R1M/cache"
fi
[ -e "$RES/rankings_ers.npz" ] || { log "ERS"; "$PY" "$CODE/scripts/retrieval_1m.py" ers --emb-dir "$EMB" \
  --cache "$R1M/cache/retrieval_1m_gallery" --reranker "$RERANKER" --hub-coef "$HUB_COEF" --out-dir "$RES"; }
log "done -> $RES/retrieval_1m.json"
