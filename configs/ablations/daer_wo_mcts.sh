#!/usr/bin/env bash
# daer_wo_mcts: w/o MCTS optimisation; the policy never searches, the calibration stays C = 0 (A_initial).
# Phase 2 of 3DAlign-DAER (configs/daer.sh: from the phase-1b checkpoint, steps 300-1,300) with one setting changed.
#   [GPUS=4] [PORT=29500] bash configs/ablations/daer_wo_mcts.sh   -> $DAER_RUNS/daer_wo_mcts/
set -euo pipefail
RUN=daer_wo_mcts bash "$(dirname "$0")/../daer.sh" model.dap.mcts_start_step=1000000000 "$@"
