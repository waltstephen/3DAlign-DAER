#!/usr/bin/env python
"""Text2Shape retrieval protocol (Table 2) for the Text2Shape encoders (Chen et al. 2018): inputs and scoring.

    python baselines/text2shape/protocol.py inputs --t2s-dir <shapenet dir> --csv captions.tablechair.csv \
        --clouds p2w.test.npz --out inputs.npz
    python baselines/text2shape/protocol.py score --inputs inputs.npz --emb <dir with shapes.npy, texts.npy> \
        --out-dir $DAER_RESULTS/baselines/text2shape/text2shape

``inputs``: shapes and captions of ``daer.eval.text2shape.split_protocol`` (the Text2Shape test shapes with a
Parts2Words cloud, in split order, and all their raw CSV descriptions). Text2Shape embeds its own coloured 32^3
voxelisation of each ShapeNet id; captions are converted to its input form (word ids of ``shapenet.json``,
zero-padded to the processed captions' length) with ``t2s_tokens.convert``. Output npz: ``uids``, ``cap_shape``
(caption -> shape index), ``cap_ids`` (n_captions, L) int32, ``cap_text``; statistics in ``<out>.json``.

``score``: cosine retrieval on the embeddings of ``embed.py`` (rows in the ``inputs`` order), metrics and rankings
written by ``result_files.text2shape_from_embeddings``.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1] / "src")]

import numpy as np

from result_files import text2shape_from_embeddings
from t2s_tokens import convert


def inputs(a) -> int:
    from daer.eval.text2shape import NpzClouds, split_protocol

    uids, caps = split_protocol(a.t2s_dir, a.csv, NpzClouds(a.clouds))
    vjs = json.load(open(Path(a.t2s_dir) / "shapenet.json"))
    w2i = vjs["word_to_idx"]
    toks, stats = convert([uids[si].split("_", 1)[1] for si, _ in caps], [t for _, t in caps], vjs)
    with open(Path(a.t2s_dir) / "processed_captions_test.p", "rb") as fh:
        length = len(pickle.load(fh)["caption_tuples"][0][0])
    ids = np.zeros((len(caps), length), np.int32)
    n_trunc = 0
    for r, tk in enumerate(toks):
        v = [int(w2i[t]) for t in tk]
        n_trunc += int(len(v) > length)
        ids[r, :min(len(v), length)] = v[:length]
    assert (ids[:, 0] > 0).all(), "empty caption after tokenisation"
    stats |= dict(n_shapes=len(uids), n_captions=len(caps), padded_length=length, truncated_captions=n_trunc)
    np.savez(a.out, uids=np.array(uids), cap_shape=np.array([s for s, _ in caps], np.int64), cap_ids=ids,
             cap_text=np.array([t for _, t in caps]))
    Path(a.out).with_suffix(".json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats))
    return 0


def score(a) -> int:
    inp = np.load(a.inputs)
    emb = Path(a.emb)
    meta = {"model": "Text2Shape (Chen et al. 2018) LBA encoders, model.ckpt-7500",
            "embedding": json.loads((emb / "embed_meta.json").read_text())}
    r = text2shape_from_embeddings(np.load(emb / "shapes.npy"), np.load(emb / "texts.npy"), inp["cap_shape"],
                                   [str(u) for u in inp["uids"]], a.out_dir, meta)
    print(json.dumps({d: r[d] for d in ("S2T", "T2S")}))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("inputs")
    p.add_argument("--t2s-dir", required=True, help="text2shape-data shapenet dir (shapenet.json, processed captions)")
    p.add_argument("--csv", required=True)
    p.add_argument("--clouds", required=True, help="Parts2Words clouds of the test shapes (p2w.test.npz)")
    p.add_argument("--out", required=True)
    p = sub.add_parser("score")
    p.add_argument("--inputs", required=True)
    p.add_argument("--emb", required=True)
    p.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    return inputs(a) if a.cmd == "inputs" else score(a)


if __name__ == "__main__":
    raise SystemExit(main())
