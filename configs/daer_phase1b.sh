#!/usr/bin/env bash
# Phase 1b of 3DAlign-DAER: weights of phase 1 (INIT), DAP pooling added; DAP queries / keys (lr 2e-3) and the gate
# (lr 1e-2, equal initialisation) are learned by gradient with the phase-1 loss on the DAP embedding, calibration
# C = 0 (policy off). Fresh optimizer; 300 steps of a schedule with warm-up 100 and cosine to step 1,300; batch
# 64 per GPU x 4 GPUs x gradient accumulation 4 = 1,024 pairs.
#   [GPUS=4] [PORT=29500] [INIT=$DAER_RUNS/daer_phase1/ckpt/last.ckpt] bash configs/daer_phase1b.sh [overrides]
#     -> $DAER_RUNS/daer_phase1b/
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
RUNS=${DAER_RUNS:-$ROOT/runs}
GPUS=${GPUS:-4}
INIT=${INIT:-$RUNS/daer_phase1/ckpt/last.ckpt}
RUN=${RUN:-daer_phase1b} CFG=configs/daer_dap.yaml GPUS=$GPUS CKPT_EVERY=${CKPT_EVERY:-100} \
  TRAIN_ARGS="--init-from $INIT --init-mode weights --skip-final-validate" \
  bash "$ROOT/scripts/train.sh" data.batch_size=64 trainer.accumulate_grad_batches=$((16 / GPUS)) \
  model.total_steps=1300 model.warmup_steps=100 trainer.val_check_interval=100000 \
  model.dap.gate_trainable=true trainer.max_steps=300 "$@"
