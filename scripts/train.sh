#!/usr/bin/env bash
# Single-node launcher of scripts/train.py (torchrun, one process per GPU), used by the configs/*.sh run scripts.
#   RUN=<run name> CFG=<config yaml> [GPUS=8] [PORT=29500] [CKPT_EVERY=250] [TRAIN_ARGS="--init-from ..."] \
#     bash scripts/train.sh [key=value overrides ...]
# Output: $DAER_RUNS/<RUN>/ (default runs/<RUN>/): ckpt/last.ckpt (every CKPT_EVERY steps) and
# logs/version_0/{hparams.yaml,metrics.csv}. An existing complete ckpt/last.ckpt is resumed.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
RUN=${RUN:?run name}
CFG=${CFG:?config}
GPUS=${GPUS:-8}
PORT=${PORT:-29500}
OUT=${DAER_RUNS:-$ROOT/runs}/$RUN
mkdir -p "$OUT"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} TORCH_NCCL_ASYNC_ERROR_HANDLING=1
# shellcheck disable=SC2086  # TRAIN_ARGS holds several arguments
exec "${PYTHON:-python}" -m torch.distributed.run --nnodes 1 --nproc-per-node "$GPUS" --master-addr 127.0.0.1 \
  --master-port "$PORT" scripts/train.py --config "$CFG" --output-dir "$OUT" --ckpt-every "${CKPT_EVERY:-250}" \
  ${TRAIN_ARGS:-} trainer.num_nodes=1 trainer.devices="$GPUS" "$@"
