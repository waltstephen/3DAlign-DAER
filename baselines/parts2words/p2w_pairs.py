#!/usr/bin/env python
"""Caption / shape pair lists for ``p2w_score.py`` and the validation split lists of the Parts2Words training.

    python baselines/parts2words/p2w_pairs.py --p2w-dir <Parts2Words data release> --t2s-dir <shapenet dir> \
        --csv captions.tablechair.csv --clouds p2w.test.npz --out-dir OUT

Writes to OUT:
* ``pairs_test_raw.json``: the Text2Shape retrieval protocol (``daer.eval.text2shape.split_protocol``: test shapes
  with a Parts2Words cloud, their ``captions.tablechair.csv`` descriptions), each description paired with its
  Parts2Words token form from ``vocab/shapenet.json`` (per shape, greedy maximum word-set Jaccard matching; a
  description without a counterpart keeps its in-vocabulary words);
* ``pairs_val_p2w.json``: the Text2Shape val shapes present in ``shapenetv2_level_1.pkl`` with all their Parts2Words
  captions (``PrecompDataset`` order), the epoch-selection set;
* ``split/val_<synset>.txt``: the val id lists (held-out loader of the training config); ``pairs_stats.json``.
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np

SYN = {"chair": "03001627", "table": "04379243"}


def words(t: str) -> set:
    return set(re.findall(r"[a-z0-9]+", t.lower()))


def match_tokens(raw: list, cand: list, w2i: dict) -> tuple[list, list]:
    """Greedy one-to-one matching of raw descriptions to Parts2Words token lists by word-set Jaccard similarity
    (pairs taken in decreasing similarity). Returns the token list per description and the matched similarities."""
    J = np.array([[len(words(r) & set(c)) / max(1, len(words(r) | set(c))) for c in cand] for r in raw]) \
        if cand else np.zeros((len(raw), 0))
    used, match = set(), [None] * len(raw)
    for flat in np.argsort(-J, axis=None) if J.size else []:
        i, j = divmod(int(flat), J.shape[1])
        if match[i] is None and j not in used:
            match[i] = j
            used.add(j)
    toks = [cand[m] if m is not None else [w for w in re.findall(r"[a-z0-9]+", r.lower()) if w in w2i]
            for r, m in zip(raw, match)]
    return toks, [float(J[i, m]) for i, m in enumerate(match) if m is not None]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--p2w-dir", required=True)
    ap.add_argument("--t2s-dir", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--clouds", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    from daer.eval.text2shape import NpzClouds, split_protocol

    pd, out = Path(args.p2w_dir), Path(args.out_dir)
    (out / "split").mkdir(parents=True, exist_ok=True)
    vj = json.load(open(pd / "vocab" / "shapenet.json"))
    p2w_caps = defaultdict(list)
    for c in vj["captions"]:
        p2w_caps[c["model"]].append(list(c["caption"]))
    keys = set(pickle.load(open(pd / "shapenetv2_level_1.pkl", "rb")).keys())
    stats = {}

    # Text2Shape val shapes present in the pkl -> val lists + Parts2Words-style pairs
    with open(Path(args.t2s_dir) / "processed_captions_val.p", "rb") as fh:
        tup = pickle.load(fh)["caption_tuples"]
    val = defaultdict(list)
    for _, cat, nrrd in tup:
        syn = SYN.get(str(cat).lower(), str(cat))
        mid = str(nrrd).split(".")[0]
        if mid in keys and mid not in val[syn]:
            val[syn].append(mid)
    pv = []
    for syn in ("03001627", "04379243"):
        (out / "split" / f"val_{syn}.txt").write_text("\n".join(val[syn]) + "\n")
        pv += [[f"{syn}_{mid}", toks, ""] for mid in val[syn] for toks in p2w_caps[mid]]
    json.dump({"name": "p2w_val", "pairs": pv}, open(out / "pairs_val_p2w.json", "w"))
    stats["val"] = {"shapes": len({p[0] for p in pv}), "captions": len(pv)}

    uids, caps = split_protocol(args.t2s_dir, args.csv, NpzClouds(args.clouds))
    by_shape = defaultdict(list)
    for si, t in caps:
        by_shape[si].append(t)
    pairs, jac = [], []
    for si, uid in enumerate(uids):
        toks, sims = match_tokens(by_shape[si], p2w_caps[uid.split("_", 1)[1]], vj["word_to_idx"])
        pairs += [[uid, tk, r] for tk, r in zip(toks, by_shape[si])]
        jac += sims
    json.dump({"name": "p2w_raw_full", "pairs": pairs}, open(out / "pairs_test_raw.json", "w"))
    stats["test_raw"] = {"shapes": len(uids), "captions": len(pairs), "matched": len(jac),
                         "jaccard_mean": float(np.mean(jac))}
    (out / "pairs_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
