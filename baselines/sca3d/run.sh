#!/usr/bin/env bash
# SCA3D on Text2Shape retrieval (Table 2): the checkpoint published by its authors (checkpoint_78.pth, Google Drive)
# with the official code (3DAgentWorld/SCA3D, three edits in patch.py), Parts2Words clouds of the test shapes and
# their Text2Shape CSV captions.
#   bash baselines/sca3d/run.sh [setup] [test]       (one GPU)
# -> $DAER_RESULTS/baselines/sca3d/text2shape/
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common.sh"
E=$ENVS/parts2words
SCA3D_COMMIT=f3f77e527eb5f1bd702b6a81cdb4436d9fa1603c
CODE=$DAER_WORK/baselines/sca3d/SCA3D
CKPT=$BW/sca3d/sca3d_checkpoint_78.pth
CFG=$DAER_WORK/baselines/sca3d/sca3d.yaml
O=$DAER_RESULTS/baselines/sca3d/text2shape
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python   # tensorboard_logger's generated protobuf code
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1              # the official checkpoints pickle an argparse Namespace

for st in ${*:-setup test}; do
  log "$st"
  case $st in
    setup)
      parts2words_env "$E"
      clone_at 3DAgentWorld/SCA3D $SCA3D_COMMIT "$REPOS/SCA3D"
      "$E/bin/python" "$HERE/patch.py" "$REPOS/SCA3D" "$CODE"
      gdrive_file 1uh_exEcNpB9uTwSheLkAPI6S5LQmradN "$CKPT"
      # the official config/SCA3D.yaml with the data paths of this machine (recipe values unchanged)
      "$E/bin/python" - "$REPOS/SCA3D/config/SCA3D.yaml" "$CFG" "$P2W_DATA" "$DAER_WORK/baselines/sca3d/run" <<'EOF'
import sys, yaml
src, out, shapenet, save = sys.argv[1:]
c = yaml.safe_load(open(src))
c["GENERAL"] |= dict(home="/", shapenet_path=shapenet, save_dir=save)
d = f"{shapenet}/split_shape_captioner"
c["MATCHING"]["data_split"] = {"train_data": [f"{d}/train_03001627.txt", f"{d}/train_04379243.txt"],
                               "test_data": [f"{d}/test_03001627.txt", f"{d}/test_04379243.txt"]}
yaml.safe_dump(c, open(out, "w"), sort_keys=False)
EOF
      ;;
    test)
      "$E/bin/python" "$HERE/export.py" --sca3d "$CODE" --config "$CFG" --ckpt "$CKPT" --t2s-dir "$T2S_DIR" \
        --csv "$T2S_CSV" --clouds "$P2W_NPZ" --code-commit $SCA3D_COMMIT --out-dir "$O" ;;
    *) echo "unknown stage $st" >&2; exit 2 ;;
  esac
done
