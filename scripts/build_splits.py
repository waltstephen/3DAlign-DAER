#!/usr/bin/env python
"""Build the index files of a packed corpus (daer.data.packed format) from its captions.

    python scripts/build_splits.py --root $DAER_DATA/corpus --captions captions.csv \
        [--exclude-lvis lvis_testset.txt] [--exclude-ids $DAER_DATA/corpus/t2s_{val,test}_ids.txt ...] \
        [--holdout-pool ids.txt] [--n-query 5000] [--n-val 5000] [--seed 0]

Every valid packed object with at least one caption (CSV rows ``object_id,caption``, optional header) is used.
Objects listed in ``--exclude-ids`` files or in the Uni3D Objaverse-LVIS test list (``--exclude-lvis``, object id in
the third column) are never used. From the remaining objects of ``--holdout-pool`` (default: all), one
``numpy.random.default_rng(seed)`` permutation draws ``--n-query`` held-out query objects and then ``--n-val``
validation objects. Splits written to ``--root``:

* ``train``: one row per (object, caption) of every other object, rows in random order (same generator);
* ``val``: the validation objects with their first caption (validation during training);
* ``retrieval_1m_query``: the query objects with their first caption, label = query index (text queries of the
  1M-object retrieval benchmark, whose gallery is written by scripts/build_retrieval_1m_splits.py);
* ``splits_meta.json``: counts.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

csv.field_size_limit(1 << 30)


def load_captions(path: str) -> dict:
    """object id -> list of non-empty captions (CSV order)."""
    caps = defaultdict(list)
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.reader(fh):
            if len(row) < 2 or row[:2] == ["object_id", "caption"]:
                continue
            c = row[-1].strip()
            if c:
                caps[row[0].strip()].append(c)
    return caps


def write_index(root: Path, split: str, shard_names, items) -> None:
    """items: list of (shard_idx, row, label, caption)."""
    shard = np.array([it[0] for it in items], np.int16)
    row = np.array([it[1] for it in items], np.int32)
    label = np.array([it[2] for it in items], np.int32)
    caps = [it[3].encode("utf-8") for it in items]
    off = np.zeros(len(caps) + 1, np.int64)
    off[1:] = np.cumsum([len(c) for c in caps])
    np.savez(root / f"{split}.npz", shard=shard, row=row, label=label, cap_off=off,
             shard_names=np.array(shard_names))
    with open(root / f"{split}.captions.bin", "wb") as fh:
        fh.write(b"".join(caps))
    print(f"[splits] {split}: {len(items)} rows", flush=True)


def read_ids(path: str) -> set:
    return {l.strip() for l in open(path) if l.strip()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="packed corpus root (contains shards/)")
    ap.add_argument("--captions", required=True, help="CSV object_id,caption")
    ap.add_argument("--exclude-lvis", default=None, help="Uni3D objaverse_lvis/lvis_testset.txt")
    ap.add_argument("--exclude-ids", nargs="*", default=[], help="files with one object id per line")
    ap.add_argument("--holdout-pool", default=None, help="file of object ids eligible as query / validation objects")
    ap.add_argument("--n-query", type=int, default=5000)
    ap.add_argument("--n-val", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root = Path(args.root)
    sdir = root / "shards"
    shard_names = sorted(p.name[: -len(".ids.txt")] for p in sdir.glob("*.ids.txt"))
    caps = load_captions(args.captions)
    excl = set()
    if args.exclude_lvis:
        for line in open(args.exclude_lvis):
            parts = line.strip().split(",")
            if len(parts) >= 3:
                excl.add(parts[2])
    for f in args.exclude_ids:
        excl |= read_ids(f)
    print(f"[splits] {len(excl)} excluded ids", flush=True)

    objs = []  # (shard_idx, row, object id)
    for si, name in enumerate(shard_names):
        ids = (sdir / f"{name}.ids.txt").read_text().split("\n")[:-1]
        valid = np.load(sdir / f"{name}.valid.npy")
        assert len(ids) == len(valid), name
        for r, (uid, ok) in enumerate(zip(ids, valid)):
            if ok and uid in caps:
                objs.append((si, r, uid))
    print(f"[splits] {len(objs)} valid captioned objects in {len(shard_names)} shards", flush=True)

    pool = read_ids(args.holdout_pool) if args.holdout_pool else None
    rng = np.random.default_rng(args.seed)
    cand = [i for i, o in enumerate(objs) if (pool is None or o[2] in pool) and o[2] not in excl]
    pick = rng.permutation(len(cand))
    query = [cand[j] for j in pick[: args.n_query]]
    val = [cand[j] for j in pick[args.n_query: args.n_query + args.n_val]]
    held = set(query) | set(val)

    train = []
    for i, (si, r, uid) in enumerate(objs):
        if i in held or uid in excl:
            continue
        for c in caps[uid]:
            train.append((si, r, -1, c))
    train = [train[j] for j in rng.permutation(len(train))]
    write_index(root, "train", shard_names, train)
    write_index(root, "val", shard_names, [(objs[i][0], objs[i][1], -1, caps[objs[i][2]][0]) for i in val])
    if query:
        write_index(root, "retrieval_1m_query", shard_names,
                    [(objs[i][0], objs[i][1], q, caps[objs[i][2]][0]) for q, i in enumerate(query)])
    meta = {"n_objects": len(objs), "n_train_pairs": len(train), "n_val": len(val), "n_query": len(query),
            "n_excluded_ids": len(excl), "shards": shard_names}
    (root / "splits_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k != "shards"}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
