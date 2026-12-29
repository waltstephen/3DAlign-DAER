#!/usr/bin/env bash
# ablation_egreedy: epsilon-greedy tree selection (random child with probability 0.1, else the best value).
# Phase 2 of 3DAlign-DAER (configs/daer.sh: from the phase-1b checkpoint, steps 300-1,300) with one setting changed.
#   [GPUS=4] [PORT=29500] bash configs/ablations/ablation_egreedy.sh   -> $DAER_RUNS/ablation_egreedy/
set -euo pipefail
RUN=ablation_egreedy bash "$(dirname "$0")/../daer.sh" model.dap.mcts.selection=egreedy model.dap.mcts.epsilon=0.1 "$@"
