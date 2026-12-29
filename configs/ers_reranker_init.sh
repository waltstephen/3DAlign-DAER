#!/usr/bin/env bash
# Run ers_reranker_init: the ERS re-ranker trained from scratch for 20,000 steps on the ers_pool training pairs
# (training objects outside the 1M gallery), listwise over 32 candidates with negatives stratified by the cosine
# ranking of the pool (field gd), only queries whose own object ranks <= 200. Continued by configs/ers_reranker.sh.
#   MINING_CKPT=<checkpoint> GPUS=0,1,2,3 bash configs/ers_reranker_init.sh
# MINING_CKPT: point-tower checkpoint whose global embedding ranks the training pool for negative mining (field gd,
# scripts/cache_tokens.py --head d=...); the released re-ranker was mined with a phase-1 point tower (no DAP) whose
# weights were averaged 0.5/0.5 with its Uni3D-g initialization.
# Preparation (skipped when present; the passes use every GPU of GPUS, training runs on the first):
#   $DAER_WORK/retrieval_1m/ers_pool.texts.npy     caption embeddings of ers_pool (scripts/embed_captions.py)
#   $DAER_WORK/retrieval_1m/cache/ers_pool.*       Uni3D-g token cache + field gd (scripts/cache_tokens.py)
# Paths: DAER_DATA / DAER_MODELS / DAER_WORK / DAER_RUNS (daer.paths). Output: $DAER_RUNS/ers_reranker_init/
# {last.pt, train_log.jsonl, args.json}.
set -euo pipefail
CODE=$(cd "$(dirname "$0")/.." && pwd)
R1M=${DAER_WORK:-$CODE/work}/retrieval_1m
RUNS=${DAER_RUNS:-$CODE/runs}
PY=${PYTHON:-python}
GPUS=${GPUS:-0}
export CUDA_VISIBLE_DEVICES=$GPUS
NG=$(echo "$GPUS" | tr ',' '\n' | wc -l)
TR=("$PY" -m torch.distributed.run --nproc-per-node "$NG" --master-port "${PORT:-29620}")

[ -e "$R1M/ers_pool.texts.npy" ] || "${TR[@]}" "$CODE/scripts/embed_captions.py" --split ers_pool \
  --out "$R1M/ers_pool"
[ -e "$R1M/cache/ers_pool.DONE" ] || "${TR[@]}" "$CODE/scripts/cache_tokens.py" --split ers_pool \
  --head "d=${MINING_CKPT:?MINING_CKPT}" --out-dir "$R1M/cache"

CUDA_VISIBLE_DEVICES=${GPUS%%,*} "$PY" "$CODE/scripts/train_reranker.py" --cache "$R1M/cache/ers_pool" \
  --pool-texts "$R1M/ers_pool.texts.npy" --mine-dir "$R1M/mine" --stage1-field gd \
  --mine-m 1000 --neg-strata 1-10:8,11-50:10,51-200:8,201-1000:4,rand:1 --pos-max-rank 200 --k 32 --batch 64 \
  --steps 20000 --lr 2e-4 --wd 0.05 --warmup 1000 --d-model 512 --layers 4 --heads 8 --dropout 0.1 \
  --fuse-init 50 --holdout 3000 --eval-every 2000 --workers 10 --seed 0 \
  --out "$RUNS/ers_reranker_init"
