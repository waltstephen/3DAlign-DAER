#!/usr/bin/env python
"""Caption embeddings of a packed split with the frozen EVA02-E-14-plus text tower (bf16 autocast, multi-GPU).

The text tower is frozen in Uni3D-g and in every 3DAlign-DAER model, so one pass serves all of them. Used for the
``ers_pool`` captions: the caption bank of the hub offsets (``scripts/hub_offsets.py``) and the training queries of
the re-ranker (``scripts/train_reranker.py``).

    torchrun --nproc-per-node 2 scripts/embed_captions.py --split ers_pool --out work/retrieval_1m/ers_pool
    # -> work/retrieval_1m/ers_pool.texts.npy (float16, L2-normalised, split row order)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
import torch.nn.functional as F

from daer.data.packed import PackedPointText
from daer.eval.common import barrier, dist_setup, save_npy
from daer.models.clip_text import OpenCLIPTextEncoder
from daer.paths import env_dir


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(env_dir("DAER_MODELS") / "eva02_e14p" / "open_clip_model.safetensors"))
    ap.add_argument("--root", default=str(env_dir("DAER_DATA") / "corpus"))
    ap.add_argument("--split", default="ers_pool")
    ap.add_argument("--out", required=True, help="output prefix (<out>.texts.npy)")
    ap.add_argument("--batch-size", type=int, default=512)
    args = ap.parse_args()
    rank, world, dev = dist_setup()
    ds = PackedPointText(args.root, args.split)
    n = len(ds)
    lo, hi = n * rank // world, n * (rank + 1) // world
    enc = OpenCLIPTextEncoder(weights=args.weights).to(dev).eval()
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(lo, hi, args.batch_size):
            texts = [ds.caption(j) for j in range(i, min(i + args.batch_size, hi))]
            pooled = enc.text(enc.tokenize(texts).to(dev))[0].float()   # OpenCLIPTextEncoder "global" before L2
            out.append(F.normalize(pooled, dim=-1).half().cpu())
            if (i - lo) // args.batch_size % 200 == 0:
                print(f"[captions] rank {rank}: {i - lo}/{hi - lo}", flush=True)
    emb = torch.cat(out).numpy() if out else np.zeros((0, 1024), np.float16)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.save(f"{args.out}.part{rank}.npy", emb)
    barrier()
    if rank == 0:
        save_npy(f"{args.out}.texts.npy", np.concatenate([np.load(f"{args.out}.part{r}.npy") for r in range(world)]))
        for r in range(world):
            Path(f"{args.out}.part{r}.npy").unlink()
        print(f"[captions] {args.split}: {n} -> {args.out}.texts.npy", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
