#!/usr/bin/env bash
# Uni3D-B / Uni3D-L (BAAI/Uni3D modelzoo/uni3d-{b,l}/model.pt) through the 3DAlign-DAER evaluation scripts:
# zero-shot classification (Table 1), few-shot linear probe on the Objaverse-LVIS embeddings (fixed queries,
# 10 seeds) and Text2Shape retrieval (Table 2). Point tower = the Uni3D checkpoint, text tower = EVA02-E-14-plus,
# as in Uni3D. Uni3D-g is the default tower of configs/daer.yaml and is evaluated by `CKPT=- bash scripts/eval_all.sh`.
#   [NGPU=1] bash baselines/uni3d/run.sh uni3d_b|uni3d_l [zeroshot] [fewshot] [text2shape]
# -> $DAER_RESULTS/baselines/<tag>/{zeroshot,fewshot,text2shape}/
set -euo pipefail
source "$(dirname "$0")/../common.sh"
TAG=${1:?uni3d_b|uni3d_l}
shift
STAGES=${*:-zeroshot fewshot text2shape}
case $TAG in
  uni3d_b) OV=(model.point_encoder.pc_model=eva02_base_patch14_448 model.point_encoder.pc_feat_dim=768) ;;
  uni3d_l) OV=(model.point_encoder.pc_model=eva02_large_patch14_448 model.point_encoder.pc_feat_dim=1024) ;;
  *) echo "unknown tag $TAG" >&2; exit 2 ;;
esac
W=$DAER_MODELS/uni3d/${TAG/_/-}/model.pt
hf_file BAAI/Uni3D "modelzoo/${TAG/_/-}/model.pt" "$W"
OV+=(model.point_encoder.ckpt="$W" "$TEXT_TOWER")
O=$DAER_RESULTS/baselines/$TAG
E=$DAER_WORK/emb/$TAG
cd "$ROOT"
for st in $STAGES; do
  log "$TAG $st"
  case $st in
    zeroshot)
      "$PY" -m torch.distributed.run --nproc-per-node "${NGPU:-1}" --master-port "${PORT:-29500}" \
        scripts/eval_zeroshot.py --config "$UNI3D_CFG" --data-root "$TEST_SETS" --out-dir "$O/zeroshot" \
        --emb-dir "$E/zeroshot" "${OV[@]}" ;;
    fewshot)
      "$PY" scripts/eval_fewshot.py --emb "$E/zeroshot/lvis.npy" --labels "$O/zeroshot/lvis.labels.npy" \
        --out "$O/fewshot/fewshot.json" ;;
    text2shape)
      "$PY" scripts/eval_text2shape.py --config "$UNI3D_CFG" --t2s-dir "$T2S_DIR" --csv "$T2S_CSV" \
        --clouds "$P2W_NPZ" --out-dir "$O/text2shape" --emb-dir "$E/text2shape" "${OV[@]}" ;;
    *) echo "unknown stage $st" >&2; exit 2 ;;
  esac
done
