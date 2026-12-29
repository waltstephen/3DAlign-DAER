#!/usr/bin/env bash
# ablation_mean_fusion: within-group mean pooling instead of the learned within-group attention (DAP queries / keys
# frozen), with its own phase 1b from the phase-1 checkpoint (ablation_mean_fusion_phase1b), then phase 2 as
# configs/daer.sh.
#   [GPUS=4] [PORT=29500] bash configs/ablations/ablation_mean_fusion.sh
#     -> $DAER_RUNS/ablation_mean_fusion_phase1b/, $DAER_RUNS/ablation_mean_fusion/
set -euo pipefail
C=$(cd "$(dirname "$0")/.." && pwd)
RUNS=${DAER_RUNS:-$(dirname "$C")/runs}
RUN=ablation_mean_fusion_phase1b bash "$C/daer_phase1b.sh" model.dap.within=mean "$@"
RUN=ablation_mean_fusion INIT=$RUNS/ablation_mean_fusion_phase1b/ckpt/last.ckpt bash "$C/daer.sh" \
  model.dap.within=mean "$@"
