#!/usr/bin/env python
"""Embed the 1M-object gallery (point clouds) and the 5,000 query captions with one model.

    torchrun --nproc-per-node 8 scripts/embed_retrieval_1m.py --ckpt checkpoints/daer.ckpt --amp \
        --out-dir work/emb/daer/retrieval_1m
    torchrun --nproc-per-node 8 scripts/embed_retrieval_1m.py --ckpt - --out-dir work/emb/uni3d_g/retrieval_1m

``--ckpt -`` = the public Uni3D-g point tower of the config. Writes ``gallery.points.npy`` / ``query.texts.npy``
(float16, L2-normalised global embeddings) and ``gallery.labels.npy`` / ``query.labels.npy`` (int32 split labels) in
``--out-dir`` (layout: :mod:`daer.retrieval.benchmark`); files that exist are kept. Gallery points run on every rank
(contiguous slices), in fp32 with TF32 matmuls or under bf16 autocast with ``--amp``; captions run on rank 0 in fp32.
Trailing ``key=value`` arguments override the config (e.g. ``model.point_encoder.ckpt=...``).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from daer.data.packed import PackedPointText
from daer.eval.common import dist_setup, embed_points, embed_texts, load_model, save_npy
from daer.paths import env_dir
from daer.retrieval.benchmark import GALLERY_SPLIT, QUERY_SPLIT


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "daer.yaml"))
    ap.add_argument("--ckpt", default="-", help="model checkpoint; '-' = the config's Uni3D-g tower")
    ap.add_argument("--root", default=str(env_dir("DAER_DATA") / "corpus"),
                    help="packed root with the retrieval_1m splits (default $DAER_DATA/corpus)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--amp", action="store_true", help="bf16 autocast for the gallery point embeddings")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rank, world, dev = dist_setup()
    module, _ = load_model(args.config, None if args.ckpt == "-" else args.ckpt, args.overrides, dev)
    if not (out / "gallery.points.npy").exists():
        ds = PackedPointText(args.root, GALLERY_SPLIT, n_points=10000)
        emb = embed_points(module, ds, dev, batch_size=args.batch_size, workers=args.workers, rank=rank, world=world,
                           out_prefix=str(out / "gallery.points"), amp=args.amp)
        if rank == 0:
            save_npy(str(out / "gallery.labels.npy"), ds.label[: len(ds)].astype(np.int32))
            save_npy(str(out / "gallery.points.npy"), emb.astype(np.float16))
            print(f"[embed] gallery points {emb.shape}", flush=True)
    if rank == 0 and not (out / "query.texts.npy").exists():
        ds = PackedPointText(args.root, QUERY_SPLIT)
        emb = embed_texts(module, [ds.caption(i) for i in range(len(ds))], dev)
        save_npy(str(out / "query.labels.npy"), ds.label[: len(ds)].astype(np.int32))
        save_npy(str(out / "query.texts.npy"), emb.astype(np.float16))
        print(f"[embed] query texts {emb.shape}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
