#!/usr/bin/env bash
# ablation_direct_mcts: direct MCTS training without phases 1 / 1b. DAP on the Uni3D-g / EVA02-E-14-plus towers, the
# policy from step 0, the gate never learned (equal initialisation), 2,800 steps (= phases 1 + 1b + 2) with warm-up 100
# and cosine to step 2,800; batch 64 per GPU x 4 GPUs x gradient accumulation 4 = 1,024 pairs.
#   [GPUS=4] [PORT=29500] bash configs/ablations/ablation_direct_mcts.sh   -> $DAER_RUNS/ablation_direct_mcts/
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
GPUS=${GPUS:-4}
RUN=ablation_direct_mcts CFG=configs/daer_dap.yaml GPUS=$GPUS CKPT_EVERY=${CKPT_EVERY:-250} \
  TRAIN_ARGS="--skip-final-validate" bash "$ROOT/scripts/train.sh" data.batch_size=64 \
  trainer.accumulate_grad_batches=$((16 / GPUS)) model.total_steps=2800 model.warmup_steps=100 \
  trainer.val_check_interval=100000 model.dap.gate_trainable=false model.dap.mcts_start_step=0 \
  trainer.max_steps=2800 "$@"
