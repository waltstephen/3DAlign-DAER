#!/usr/bin/env python
"""Pack a text-3D pair corpus into memory-mappable point shards (format of daer.data.packed).

    python scripts/pack_corpus.py --captions captions.csv --points-dir clouds/ --out $DAER_DATA/corpus \
        [--name shard] [--n-points 10000] [--shard-size 200000] [--workers 16]

Input:
* ``--captions``: CSV rows ``object_id,caption`` (an optional header row ``object_id,caption``; an object may have
  several rows); every object id that appears is packed.
* ``--points-dir``: one ``<object_id>.npy`` per object, an (N, 6) float array of xyz + rgb with rgb in [0, 1], in
  the y-up axis convention of the Uni3D test sets.

Output (``--out``): ``shards/<name>_<k>.{xyz.npy (float16 (n, P, 3)), rgb.npy (uint8 (n, P, 3), rgb x 255),
ids.txt, valid.npy}`` with the objects in sorted id order. Each object keeps a fixed random subset of ``P =
--n-points`` points (``numpy.random.default_rng`` seeded by the md5 of its id; sampling with replacement when
N < P). Objects whose file is missing, unreadable or non-finite are kept as rows with ``valid = False``.
Several sources can be packed into one root under different ``--name`` prefixes; a source stored in another axis
convention gets a 3x3 rotation in ``<out>/axis_map.json`` ({name: matrix}, applied on read by daer.data.packed).
The training / validation index files are written next by ``scripts/build_splits.py``.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

csv.field_size_limit(1 << 30)


def read_object_ids(path: str) -> list:
    ids = set()
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.reader(fh):
            if len(row) >= 2 and row[:2] != ["object_id", "caption"] and row[0].strip():
                ids.add(row[0].strip())
    return sorted(ids)


def _seed(uid: str) -> int:
    return int.from_bytes(hashlib.md5(uid.encode()).digest()[:8], "little")


def _work(args):
    points_dir, uids, rows, out, name, P = args
    xyz_mm = np.load(f"{out}/{name}.xyz.npy", mmap_mode="r+")
    rgb_mm = np.load(f"{out}/{name}.rgb.npy", mmap_mode="r+")
    ok = np.zeros(len(rows), bool)
    for j, (uid, r) in enumerate(zip(uids, rows)):
        try:
            a = np.asarray(np.load(Path(points_dir) / f"{uid}.npy"), np.float32)
            if a.ndim != 2 or a.shape[1] < 6:
                raise ValueError(f"expected (N, 6) points, got {a.shape}")
            a = a[np.random.default_rng(_seed(uid)).choice(len(a), P, replace=len(a) < P)]
            if not np.isfinite(a).all():
                raise ValueError("non-finite values")
            xyz_mm[r] = a[:, :3].astype(np.float16)
            rgb_mm[r] = np.clip(np.rint(a[:, 3:6] * 255.0), 0, 255).astype(np.uint8)
            ok[j] = True
        except (OSError, ValueError) as e:
            print(f"[pack] {uid}: {type(e).__name__}: {e}", file=sys.stderr)
    xyz_mm.flush()
    rgb_mm.flush()
    return rows, ok


def pack_shard(points_dir: str, uids: list, out: Path, name: str, n_points: int, workers: int,
               chunk: int = 2000) -> int:
    n = len(uids)
    np.lib.format.open_memmap(out / f"{name}.xyz.npy", mode="w+", dtype=np.float16, shape=(n, n_points, 3)).flush()
    np.lib.format.open_memmap(out / f"{name}.rgb.npy", mode="w+", dtype=np.uint8, shape=(n, n_points, 3)).flush()
    jobs = [(points_dir, uids[i:i + chunk], list(range(i, min(n, i + chunk))), str(out), name, n_points)
            for i in range(0, n, chunk)]
    valid = np.zeros(n, bool)
    if workers > 1:
        with Pool(workers) as pool:
            for rows, ok in pool.imap_unordered(_work, jobs):
                valid[rows] = ok
    else:
        for job in jobs:
            rows, ok = _work(job)
            valid[rows] = ok
    np.save(out / f"{name}.valid.npy", valid)
    (out / f"{name}.ids.txt").write_text("".join(f"{u}\n" for u in uids))
    return int(valid.sum())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--captions", required=True, help="CSV object_id,caption")
    ap.add_argument("--points-dir", required=True, help="dir with <object_id>.npy (N, 6) xyz + rgb in [0, 1]")
    ap.add_argument("--out", required=True, help="corpus root (shards/ is created inside)")
    ap.add_argument("--name", default="shard", help="shard name prefix of this source (no '_')")
    ap.add_argument("--n-points", type=int, default=10000)
    ap.add_argument("--shard-size", type=int, default=200000)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    if "_" in args.name:
        ap.error("--name must not contain '_'")

    uids = read_object_ids(args.captions)
    sdir = Path(args.out) / "shards"
    sdir.mkdir(parents=True, exist_ok=True)
    for k, i in enumerate(range(0, len(uids), args.shard_size)):
        name = f"{args.name}_{k:02d}"
        part = uids[i:i + args.shard_size]
        n_ok = pack_shard(args.points_dir, part, sdir, name, args.n_points, args.workers)
        print(f"[pack] {name}: {n_ok}/{len(part)} valid", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
