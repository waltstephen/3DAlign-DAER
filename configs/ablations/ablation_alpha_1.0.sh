#!/usr/bin/env bash
# ablation_alpha_1.0: internal reward only (alpha = 1).
# Phase 2 of 3DAlign-DAER (configs/daer.sh: from the phase-1b checkpoint, steps 300-1,300) with one setting changed.
#   [GPUS=4] [PORT=29500] bash configs/ablations/ablation_alpha_1.0.sh   -> $DAER_RUNS/ablation_alpha_1.0/
set -euo pipefail
RUN=ablation_alpha_1.0 bash "$(dirname "$0")/../daer.sh" model.dap.alpha=1.0 "$@"
