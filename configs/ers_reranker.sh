#!/usr/bin/env bash
# Run ers_reranker (the re-ranker of ERS): ers_reranker_init continued for 4,000 steps (lr 1e-4, warm-up 200) against
# the hub-corrected stage 1 s1 = cos - 0.8 h(o): half of ers_pool (seed 777) becomes the caption bank of h(o)
# (log-sum-exp, scale 56), the other half the training gallery / queries; negatives are mined by s1 and the training
# score is rr + fuse * s1. Needs the outputs of configs/ers_reranker_init.sh (pool caption embeddings, token cache
# with field gd, $DAER_RUNS/ers_reranker_init/last.pt).
#   GPUS=0 bash configs/ers_reranker.sh
# Paths: DAER_DATA / DAER_MODELS / DAER_WORK / DAER_RUNS (daer.paths). Output: $DAER_RUNS/ers_reranker/{last.pt,
# train_log.jsonl, args.json}; last.pt is the re-ranker file read by scripts/retrieval_1m.py ers --reranker.
set -euo pipefail
CODE=$(cd "$(dirname "$0")/.." && pwd)
R1M=${DAER_WORK:-$CODE/work}/retrieval_1m
RUNS=${DAER_RUNS:-$CODE/runs}
PY=${PYTHON:-python}
GPUS=${GPUS:-0}
for f in "$R1M/ers_pool.texts.npy" "$R1M/cache/ers_pool.DONE" "$RUNS/ers_reranker_init/last.pt"; do
  [ -e "$f" ] || { echo "missing $f: run configs/ers_reranker_init.sh first" >&2; exit 1; }
done

CUDA_VISIBLE_DEVICES=${GPUS%%,*} "$PY" "$CODE/scripts/train_reranker.py" --cache "$R1M/cache/ers_pool" \
  --pool-texts "$R1M/ers_pool.texts.npy" --mine-dir "$R1M/mine" --stage1-field gd \
  --mine-m 1000 --neg-strata 1-10:8,11-50:10,51-200:8,201-1000:4,rand:1 --pos-max-rank 200 --k 32 --batch 64 \
  --steps 4000 --lr 1e-4 --wd 0.05 --warmup 200 --d-model 512 --layers 4 --heads 8 --dropout 0.1 \
  --fuse-init 50 --holdout 3000 --eval-every 2000 --workers 10 --seed 0 \
  --hub-coef 0.8 --hub-bank-frac 0.5 --init "$RUNS/ers_reranker_init/last.pt" \
  --out "$RUNS/ers_reranker"
