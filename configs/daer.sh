#!/usr/bin/env bash
# Phase 2 of 3DAlign-DAER (the final model): continues phase 1b (weights, optimizer, schedule and step counter) from
# step 300 to step 1,300 with the gate frozen; from step 300 the MCTS attention policy searches every 10 steps over
# edits of the DAP calibration C (hybrid reward, alpha 0.5) before the step's loss is computed. Batch 64 per GPU x
# 4 GPUs x gradient accumulation 4 = 1,024 pairs.
#   [GPUS=4] [PORT=29500] [INIT=$DAER_RUNS/daer_phase1b/ckpt/last.ckpt] bash configs/daer.sh [overrides]
#     -> $DAER_RUNS/daer/   (scripts/export_checkpoint.py turns ckpt/last.ckpt into the weights-only daer.ckpt)
# The ablation scripts in configs/ablations/ call this script with RUN=<tag> and their overrides.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
RUNS=${DAER_RUNS:-$ROOT/runs}
GPUS=${GPUS:-4}
INIT=${INIT:-$RUNS/daer_phase1b/ckpt/last.ckpt}
RUN=${RUN:-daer} CFG=configs/daer_dap.yaml GPUS=$GPUS CKPT_EVERY=${CKPT_EVERY:-100} \
  TRAIN_ARGS="--init-from $INIT --init-mode full --skip-final-validate" \
  bash "$ROOT/scripts/train.sh" data.batch_size=64 trainer.accumulate_grad_batches=$((16 / GPUS)) \
  model.total_steps=1300 model.warmup_steps=100 trainer.val_check_interval=100000 \
  model.dap.gate_trainable=false model.dap.mcts_start_step=300 trainer.max_steps=1300 "$@"
