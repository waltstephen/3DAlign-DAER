#!/usr/bin/env bash
# Phase 1 of 3DAlign-DAER: from the Uni3D-g / EVA02-E-14-plus towers, train the top 8 point blocks, norms and
# projection, the logit scale and HAF with InfoNCE (negatives gathered over GPUs) + 0.5 HAF InfoNCE + 1.0 feature
# distillation; 1,500 steps of a 4,500-step cosine schedule (warm-up 500, lr 1e-4), batch 64 per GPU x 8 GPUs x
# gradient accumulation 2 = 1,024 pairs.
#   [GPUS=8] [PORT=29500] bash configs/daer_phase1.sh [overrides]          -> $DAER_RUNS/daer_phase1/
# GPUS sets the number of GPUs; the accumulation 16 / GPUS keeps the batch at 1,024.
set -euo pipefail
GPUS=${GPUS:-8}
RUN=${RUN:-daer_phase1} CFG=configs/daer.yaml GPUS=$GPUS CKPT_EVERY=${CKPT_EVERY:-250} \
  bash "$(dirname "$0")/../scripts/train.sh" data.batch_size=64 trainer.accumulate_grad_batches=$((16 / GPUS)) \
  model.total_steps=4500 model.temperature=0.017817 model.distill_weight=1.0 trainer.max_steps=1500 "$@"
