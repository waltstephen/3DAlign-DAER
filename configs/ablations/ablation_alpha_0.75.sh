#!/usr/bin/env bash
# ablation_alpha_0.75: hybrid reward with alpha = 0.75.
# Phase 2 of 3DAlign-DAER (configs/daer.sh: from the phase-1b checkpoint, steps 300-1,300) with one setting changed.
#   [GPUS=4] [PORT=29500] bash configs/ablations/ablation_alpha_0.75.sh   -> $DAER_RUNS/ablation_alpha_0.75/
set -euo pipefail
RUN=ablation_alpha_0.75 bash "$(dirname "$0")/../daer.sh" model.dap.alpha=0.75 "$@"
