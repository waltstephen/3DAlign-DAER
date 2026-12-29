#!/usr/bin/env bash
# Parts2Words on Text2Shape retrieval (Table 2): the official code (JLUtangchuan/Parts2Words) and its default recipe
# (config/parts2words_default.yaml: 90 epochs, the first 50 segmentation-only, batch 128, lr 1e-3, EMD matching,
# K = 10, 2,500 coloured points) trained on the Text2Shape train shapes of the Parts2Words data release. The held-out
# loader of the config reads the Text2Shape val shapes, every epoch is saved, the matching-stage epoch with the best
# S2T NDCG@5 + T2S NDCG@5 on val is selected and scored once on the test protocol.
#   bash baselines/parts2words/run.sh [setup] [pairs] [train] [select] [test]       (one GPU)
# -> $DAER_RESULTS/baselines/parts2words/text2shape/ (+ selected.json)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common.sh"
E=$ENVS/parts2words
PE=$E/bin/python
REPO=$REPOS/Parts2Words
P2W_COMMIT=da51ddebc26f0b4cddaf25d75240678d02bf0a29
WK=$DAER_WORK/baselines/parts2words
RUN=$WK/run
O=$DAER_RESULTS/baselines/parts2words/text2shape
E0=${E0:-50}
E1=${E1:-89}
EMD_WORKERS=${EMD_WORKERS:-16}
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python   # tensorboard_logger's generated protobuf code
mkdir -p "$WK"

score() {  # score <ckpt> <pairs json> <out dir>
  "$PE" "$HERE/p2w_score.py" --repo "$REPO" --config "$RUN/config.yaml" --ckpt "$1" --pairs "$2" \
    --workers "$EMD_WORKERS" --out-dir "$3"
}

cd "$ROOT"
for st in ${*:-setup pairs train select test}; do
  log "$st"
  case $st in
    setup)
      parts2words_env "$E"
      clone_at JLUtangchuan/Parts2Words $P2W_COMMIT "$REPO" ;;
    pairs)
      "$PY" "$HERE/p2w_pairs.py" --p2w-dir "$P2W_DATA" --t2s-dir "$T2S_DIR" --csv "$T2S_CSV" --clouds "$P2W_NPZ" \
        --out-dir "$WK/pairs" ;;
    train)
      mkdir -p "$RUN/runs/runX/checkpoint"
      # config/parts2words_default.yaml with the data / output paths of this machine; held-out loader = val shapes
      "$PE" - "$REPO/config/parts2words_default.yaml" "$RUN/config.yaml" "$P2W_DATA" "$RUN" "$WK/pairs/split" <<'EOF'
import sys, yaml
src, out, shapenet, run, split = sys.argv[1:]
c = yaml.safe_load(open(src))
c["GENERAL"] |= dict(home="/", shapenet_path=shapenet, save_dir=run, eval_when_training=False)
d = f"{shapenet}/split_shape_captioner"
c["MATCHING"]["data_split"] = {"train_data": [f"{d}/train_03001627.txt", f"{d}/train_04379243.txt"],
                               "test_data": [f"{split}/val_03001627.txt", f"{split}/val_04379243.txt"]}
yaml.safe_dump(c, open(out, "w"))
EOF
      "$PE" "$HERE/p2w_train.py" --repo "$REPO" --config "$RUN/config.yaml" --emd-workers "$EMD_WORKERS" ;;
    select)
      for e in $(seq "$E0" "$E1"); do
        [ -s "$RUN/val/e$e/text2shape.json" ] || score "$RUN/runs/runX/checkpoint/checkpoint_$e.pth.tar" \
          "$WK/pairs/pairs_val_p2w.json" "$RUN/val/e$e"
      done
      "$PE" - "$RUN" > "$RUN/selected.json" <<'EOF'
import glob, json, sys
r = [json.load(open(f)) for f in sorted(glob.glob(sys.argv[1] + "/val/e*/text2shape.json"))]
best = max(r, key=lambda x: x["select_score_ndcg_sum"])
print(json.dumps({"criterion": "S2T NDCG@5 + T2S NDCG@5 on the Text2Shape val shapes",
                  "epoch": best["checkpoint_epoch"], "checkpoint": best["checkpoint"],
                  "val": {d: best[d] for d in ("S2T", "T2S")},
                  "per_epoch": {x["checkpoint"]: round(x["select_score_ndcg_sum"], 3) for x in r}}, indent=1))
EOF
      log "selected epoch $("$PE" -c "import json; print(json.load(open('$RUN/selected.json'))['epoch'])")" ;;
    test)
      ck=$RUN/runs/runX/checkpoint/$("$PE" -c "import json; print(json.load(open('$RUN/selected.json'))['checkpoint'])")
      score "$ck" "$WK/pairs/pairs_test_raw.json" "$O"
      cp "$RUN/selected.json" "$O/" ;;
    *) echo "unknown stage $st" >&2; exit 2 ;;
  esac
done
