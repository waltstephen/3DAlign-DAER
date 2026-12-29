#!/usr/bin/env bash
# OpenDlign + KNN on the 1M-object gallery (Table 3): OpenDlign ViT-H-14 (HF OpenDlign/OpenDlign-Models) embeds depth
# maps projected from the gallery point clouds (opendlign.py, projection.json) and the query captions; exact
# cosine KNN by scripts/retrieval_1m.py. The Uni3D-g rows (KNN, FAISS-IVF, FAISS-HNSW, DiskANN) come from
# `CKPT=- bash scripts/eval_all.sh` and `scripts/retrieval_1m.py ann` (README.md of this directory).
#   [NGPU=4] bash baselines/opendlign/run.sh [setup] [gallery] [query] [knn]
# -> $DAER_RESULTS/baselines/opendlign/retrieval_1m/
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common.sh"
REPO=$REPOS/OpenDlign
ODL_COMMIT=91827041b880bc4693bb6f36b778a6157e656acf
CKPT=$BW/opendlign/ViT-H-14-quickgelu.pth
EMB=$DAER_WORK/emb/opendlign/retrieval_1m
O=$DAER_RESULTS/baselines/opendlign/retrieval_1m
ARGS=(--repo "$REPO" --ckpt "$CKPT" --corpus "$CORPUS" --out-dir "$EMB")

cd "$ROOT"
for st in ${*:-setup gallery query knn}; do
  log "$st"
  case $st in
    setup)
      clone_at Yebulabula/OpenDlign $ODL_COMMIT "$REPO"
      # the vendored open_clip lacks its BPE vocabulary file (git-ignored); copy the one of the open_clip package
      [ -s "$REPO/open_clip/bpe_simple_vocab_16e6.txt.gz" ] || cp "$("$PY" -c \
        'import open_clip, os; print(os.path.dirname(open_clip.__file__))')/bpe_simple_vocab_16e6.txt.gz" "$REPO/open_clip/"
      hf_file OpenDlign/OpenDlign-Models ViT-H-14-quickgelu.pth "$CKPT" ;;
    gallery)
      [ -s "$EMB/gallery.points.npy" ] || "$PY" -m torch.distributed.run --nproc-per-node "${NGPU:-1}" \
        --master-port "${PORT:-29500}" "$HERE/opendlign.py" --part gallery "${ARGS[@]}" ;;
    query)
      "$PY" "$HERE/opendlign.py" --part query "${ARGS[@]}" ;;
    knn)
      "$PY" scripts/retrieval_1m.py knn --emb-dir "$EMB" --out-dir "$O" ;;
    *) echo "unknown stage $st" >&2; exit 2 ;;
  esac
done
