#!/usr/bin/env python
"""Packed index files (:mod:`daer.data.packed` format) of the 1M-object retrieval benchmark and of the ERS training
pool, written into a packed root ``--root`` whose shards hold the point clouds of the gallery objects.

Benchmark files in ``--split-dir`` (default ``$DAER_DATA/retrieval_1m``):
``gallery_ids.txt`` (1,000,000 object ids of the Objaverse / Objaverse-XL gallery, one per line, gallery row order),
``query_ids.txt`` (the 5,000 query object ids, query row order; every query object is in the gallery) and
``query_captions.txt`` (the caption of each query object, one per line, query row order).

Two ways to build the splits:

* ``--from-files``: from the three files above over any packed root containing the gallery clouds (e.g. the gallery
  packed with ``scripts/pack_corpus.py``). Writes ``retrieval_1m_gallery`` (label = query row of the object, -1 for
  distractors) and ``retrieval_1m_query`` (captions of ``query_captions.txt``, label = query row).
* default (training corpus): over the packed corpus with the ``train`` / ``retrieval_1m_query`` splits of
  ``scripts/build_splits.py``, from ``gallery_ids.txt``. Writes ``retrieval_1m_gallery`` and ``ers_pool``: every
  object of ``train`` that is not in the gallery, one row per object (order of first appearance in ``train``) with
  the caption of that first ``train`` row. Its captions are the bank of the hub offsets and its objects the
  re-ranker training pairs.

    python scripts/build_retrieval_1m_splits.py --from-files --root $DAER_DATA/corpus
    python scripts/build_retrieval_1m_splits.py                 # training corpus, --root $DAER_DATA/corpus

An object id maps to its first valid row over the shards (sorted shard names); ids without a valid packed row are
reported and nothing is written.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from build_splits import write_index  # noqa: E402

from daer.paths import env_dir  # noqa: E402


def fail(msg: str):
    raise SystemExit(f"build_retrieval_1m_splits: {msg}")


def keys(shard: np.ndarray, row: np.ndarray) -> np.ndarray:
    """One int64 key per (shard, row) object."""
    return (np.asarray(shard).astype(np.int64) << 32) | np.asarray(row).astype(np.int64)


def captions(root: Path, split: str, cap_off: np.ndarray) -> list:
    buf = np.fromfile(root / f"{split}.captions.bin", dtype=np.uint8).tobytes()
    return [buf[cap_off[i]:cap_off[i + 1]].decode("utf-8") for i in range(len(cap_off) - 1)]


def read_lines(path: Path) -> list:
    """Lines of a text file (``\\n``-separated, one trailing newline allowed)."""
    if not path.exists():
        fail(f"missing {path}")
    lines = path.read_text(encoding="utf-8").split("\n")
    return lines[:-1] if lines and lines[-1] == "" else lines


def locate(root: Path, names: list, ids: list) -> np.ndarray:
    """(shard index, row) of every object id (first valid row over the shards in ``names`` order)."""
    want, where = set(ids), {}
    sdir = root / "shards"
    for si, name in enumerate(names):
        sid = (sdir / f"{name}.ids.txt").read_text().splitlines()
        vp = sdir / f"{name}.valid.npy"
        valid = np.load(vp) if vp.exists() else np.ones(len(sid), bool)
        for r, (uid, ok) in enumerate(zip(sid, valid)):
            if ok and uid in want and uid not in where:
                where[uid] = (si, r)
    missing = [u for u in ids if u not in where]
    if missing:
        fail(f"{len(missing)} of {len(ids)} gallery ids have no valid point cloud in {sdir} (e.g. {missing[:3]})")
    loc = np.array([where[u] for u in ids], np.int64).reshape(-1, 2)
    if len(np.unique(keys(loc[:, 0], loc[:, 1]))) != len(ids):
        fail("duplicate ids in gallery_ids.txt")
    return loc


def gallery_items(loc: np.ndarray, label: np.ndarray) -> list:
    return [(int(s), int(r), int(l), "") for (s, r), l in zip(loc, label)]


def from_files(root: Path, sdir: Path) -> dict:
    names = sorted(p.name[: -len(".ids.txt")] for p in (root / "shards").glob("*.ids.txt"))
    if not names:
        fail(f"no packed shards in {root / 'shards'}")
    gal = [u.strip() for u in read_lines(sdir / "gallery_ids.txt")]
    qids = [u.strip() for u in read_lines(sdir / "query_ids.txt")]
    caps = read_lines(sdir / "query_captions.txt")
    if len(caps) != len(qids):
        fail(f"{len(qids)} query ids but {len(caps)} captions")
    pos = {u: i for i, u in enumerate(gal)}
    missing = [u for u in qids if u not in pos]
    if missing:
        fail(f"{len(missing)} query ids are not in gallery_ids.txt (e.g. {missing[:3]})")
    loc = locate(root, names, gal)
    label = np.full(len(gal), -1, np.int64)
    label[[pos[u] for u in qids]] = np.arange(len(qids))
    write_index(root, "retrieval_1m_gallery", names, gallery_items(loc, label))
    write_index(root, "retrieval_1m_query", names,
                [(int(loc[pos[u], 0]), int(loc[pos[u], 1]), q, c) for q, (u, c) in enumerate(zip(qids, caps))])
    return {"n_gallery": len(gal), "n_queries": len(qids), "n_distractors": int((label < 0).sum())}


def from_corpus(root: Path, sdir: Path) -> dict:
    for s in ("train", "retrieval_1m_query"):
        if not (root / f"{s}.npz").exists():
            fail(f"no split {s} in {root} (scripts/build_splits.py; without the training corpus use --from-files)")
    # dict(): an NpzFile decompresses a member again on every item access
    tr, qu = dict(np.load(root / "train.npz")), dict(np.load(root / "retrieval_1m_query.npz"))
    names = [str(s) for s in tr["shard_names"]]
    if [str(s) for s in qu["shard_names"]] != names:
        fail("shard lists differ between splits")
    k_tr, k_q = keys(tr["shard"], tr["row"]), keys(qu["shard"], qu["row"])
    if not np.array_equal(qu["label"], np.arange(len(k_q))):
        fail("query labels must be the query rows")
    loc = locate(root, names, [u.strip() for u in read_lines(sdir / "gallery_ids.txt")])
    k_g = keys(loc[:, 0], loc[:, 1])
    qrow = {int(k): i for i, k in enumerate(k_q)}
    label = np.array([qrow.get(int(k), -1) for k in k_g], np.int64)
    if (label >= 0).sum() != len(k_q):
        fail("every query object must be in the gallery")
    _, first = np.unique(k_tr, return_index=True)
    first = np.sort(first)
    pool = first[~np.isin(k_tr[first], k_g)]
    if np.isin(k_tr[pool], k_q).any():
        fail("query objects must not be training objects")
    tr_caps = captions(root, "train", tr["cap_off"])
    write_index(root, "retrieval_1m_gallery", names, gallery_items(loc, label))
    write_index(root, "ers_pool", names, [(int(tr["shard"][i]), int(tr["row"][i]), -1, tr_caps[i]) for i in pool])
    return {"n_gallery": len(k_g), "n_queries": len(k_q), "n_distractors": int((label < 0).sum()),
            "n_train_objects": int(len(first)), "n_train_objects_in_gallery": int(len(first) - len(pool)),
            "n_ers_pool": int(len(pool))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(env_dir("DAER_DATA") / "corpus"),
                    help="packed root with the gallery clouds (default $DAER_DATA/corpus)")
    ap.add_argument("--split-dir", default=str(env_dir("DAER_DATA") / "retrieval_1m"),
                    help="gallery_ids.txt, query_ids.txt, query_captions.txt (default $DAER_DATA/retrieval_1m)")
    ap.add_argument("--from-files", action="store_true",
                    help="build the gallery and query splits from the files of --split-dir only (no ers_pool)")
    args = ap.parse_args()
    root, sdir = Path(args.root), Path(args.split_dir)
    meta = from_files(root, sdir) if args.from_files else from_corpus(root, sdir)
    (root / "retrieval_1m_splits.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
