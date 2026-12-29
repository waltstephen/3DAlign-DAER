#!/usr/bin/env bash
# PointCLIP, PointCLIP V2 and ULIP (PointBERT, ShapeNet55): zero-shot classification (Table 1) with the official code,
# then the few-shot linear probe (fixed queries, 10 seeds) on their Objaverse-LVIS features.
#   bash baselines/pointclip_ulip/run.sh setup        # environment $DAER_WORK/envs/pointclip_ulip, code, weights
#   bash baselines/pointclip_ulip/run.sh pointclip|pointclip_v2|ulip [zeroshot] [fewshot]
# -> $DAER_RESULTS/baselines/<tag>/{zeroshot,fewshot}/
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common.sh"
E=$ENVS/pointclip_ulip
W=$BW/pointclip_ulip
declare -A REPO=([pointclip]=PointCLIP [pointclip_v2]=PointCLIP_V2 [ulip]=ULIP)
declare -A SRC=([pointclip]=ZrrSkywalker/PointCLIP [pointclip_v2]=yangyangyang127/PointCLIP_V2 [ulip]=salesforce/ULIP)
declare -A COMMIT=([pointclip]=8656f2c0b275962da5efa6b56c691572e564b5b0
                   [pointclip_v2]=17df8a269c14cb1601b596b3bc19274964fbd0d9
                   [ulip]=95d480fe2b16c06d0558c60b5cfea981b4cdc8eb)
ULIP_CKPT=$W/ulip/checkpoint_pointbert.pt

setup() {
  layered_venv "$E" matplotlib termcolor easydict ftfy regex pyyaml
  for m in pointclip pointclip_v2 ulip; do clone_at "${SRC[$m]}" "${COMMIT[$m]}" "$REPOS/${REPO[$m]}"; done
  hf_file SFXX/ulip ULIP-1/pretrained_models/ckpt_zero-sho_classification/checkpoint_pointbert.pt "$ULIP_CKPT" dataset
  for b in RN50 ViT-B/16; do  # OpenAI CLIP weights; the vendored clip._download checks their sha256
    (cd "$REPOS/PointCLIP" && "$E/bin/python" -c "from clip import clip; clip._download(clip._MODELS['$b'], '$W/clip')")
  done
  log "setup done"
}

ARG=${1:?setup | pointclip | pointclip_v2 | ulip}
shift
if [ "$ARG" = setup ]; then
  setup
  exit 0
fi
[ -n "${REPO[$ARG]:-}" ] || { echo "unknown model $ARG" >&2; exit 2; }
O=$DAER_RESULTS/baselines/$ARG
EMB=$DAER_WORK/emb/$ARG/zeroshot
cd "$ROOT"
for st in ${*:-zeroshot fewshot}; do
  log "$ARG $st"
  case $st in
    zeroshot)
      "$E/bin/python" "$HERE/zeroshot.py" --model "$ARG" --repo "$REPOS/${REPO[$ARG]}" --ckpt "$ULIP_CKPT" \
        --data-root "$TEST_SETS" --clip-cache "$W/clip" --out-dir "$O/zeroshot" --emb-dir "$EMB" ;;
    fewshot)
      "$PY" scripts/eval_fewshot.py --emb "$EMB/lvis.npy" --labels "$O/zeroshot/lvis.labels.npy" \
        --out "$O/fewshot/fewshot.json" ;;
    *) echo "unknown stage $st" >&2; exit 2 ;;
  esac
done
