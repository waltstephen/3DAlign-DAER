#!/usr/bin/env bash
# ablation_reward_r5: external reward = R@5 on the reward set only.
# Phase 2 of 3DAlign-DAER (configs/daer.sh: from the phase-1b checkpoint, steps 300-1,300) with one setting changed.
#   [GPUS=4] [PORT=29500] bash configs/ablations/ablation_reward_r5.sh   -> $DAER_RUNS/ablation_reward_r5/
set -euo pipefail
RUN=ablation_reward_r5 bash "$(dirname "$0")/../daer.sh" model.dap.ext_metric=r5 "$@"
