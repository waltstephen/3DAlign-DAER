#!/usr/bin/env python
"""Hub offsets h(o) of the 1M gallery objects of one model (ERS stage 1).

h(o) = log-sum-exp_b(56 * <o, b>) / 56 over a bank of caption embeddings b: the captions of the training objects
outside the gallery (split ``ers_pool``, ``scripts/embed_captions.py``). Objects close to very many captions get a
large offset; stage 1 ranks by s1 = cos - 0.8 h(o). The gallery embeddings and the bank are scored in fp16 on GPU.

    python scripts/hub_offsets.py --emb-dir work/emb/daer/retrieval_1m --bank work/retrieval_1m/ers_pool.texts.npy
    # -> work/emb/daer/retrieval_1m/gallery.hub_lse56.npy (float32, gallery row order)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import torch

from daer.retrieval.benchmark import hub_path
from daer.retrieval.search import hub_offsets


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-dir", required=True, help="model directory with gallery.points.npy")
    ap.add_argument("--bank", required=True, help="caption bank embeddings (.texts.npy)")
    ap.add_argument("--beta", type=float, default=56.0)
    ap.add_argument("--out", default=None, help="default <emb-dir>/gallery.hub_lse<beta>.npy")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dt = torch.float16 if dev.type == "cuda" else torch.float32
    bank = torch.from_numpy(np.load(args.bank)).to(dev, dt)
    G = torch.from_numpy(np.asarray(np.load(Path(args.emb_dir) / "gallery.points.npy", mmap_mode="r"), np.float16))
    t0 = time.time()
    h = hub_offsets(G.to(dev, dt), bank, beta=args.beta)
    out = Path(args.out) if args.out else hub_path(args.emb_dir, args.beta)
    np.save(out, h.astype(np.float32))
    print(f"[hub] {len(h)} objects, bank {len(bank)}, beta {args.beta:g}, {time.time() - t0:.0f}s -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
