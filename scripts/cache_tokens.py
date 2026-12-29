#!/usr/bin/env python
"""Point-token cache of a packed split for the ERS re-ranker (one bf16 pass of the frozen Uni3D-g tower).

For every object of the split, row-aligned with it (``<out-dir>/<split>.<field>.npy`` memmaps):

* ``tok``  float16 (N, 64, 1024): final-layer patch tokens (fc_norm(norm(x)) -> trans2embed, the projection of the
  CLS embedding), reduced from 512 patches to 64 tokens by FPS + kNN (8) max-pooling
  (:func:`daer.utils.geometry.cluster_pool`);
* ``tokm`` float16 (N, 64, 1024): the tokens after trunk block ``--mid-block`` (24) through the same norm / projection
  and the same pooling groups;
* ``ctr``  float16 (N, 64, 3): the pooled token centres;
* ``gu``   float16 (N, 1024): Uni3D-g global embedding, L2-normalised;
* ``--head NAME=CKPT`` (repeatable): ``g<NAME>`` float16 (N, 1024), the L2-normalised global embedding of a
  point-tower checkpoint without DAP whose trainable part is the top ``40 - n_frozen_blocks`` blocks + norms +
  projection (the frozen trunk runs once, only the top blocks run again per head). The re-ranker training pool uses
  ``--head d=<mining checkpoint>`` (field ``gd``, the ranking used for negative mining).

    torchrun --nproc-per-node 4 scripts/cache_tokens.py --split retrieval_1m_gallery --out-dir work/retrieval_1m/cache
    torchrun --nproc-per-node 4 scripts/cache_tokens.py --split ers_pool --head d=MINING_CKPT \
        --out-dir work/retrieval_1m/cache

Each rank fills a contiguous slice of memmaps preallocated by rank 0; ``<split>.progress.r<rank>of<world>`` lets an
interrupted pass resume; ``<split>.DONE`` marks completion. Trailing ``key=value`` arguments override the config.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from daer.data.packed import PackedPointText
from daer.eval.common import _collate_points, assert_not_dap, barrier, dist_setup, load_model
from daer.paths import env_dir
from daer.utils.geometry import cluster_pool


def load_head(pe, ckpt: str):
    """Copy of the trainable top of the point tower (top blocks, norm, fc_norm, trans2embed) with the weights of a
    checkpoint without DAP."""
    nf = pe.cfg.n_frozen_blocks
    head = torch.nn.ModuleDict({"blocks": copy.deepcopy(pe.visual.blocks[nf:]), "norm": copy.deepcopy(pe.visual.norm),
                                "fc_norm": copy.deepcopy(pe.visual.fc_norm), "proj": copy.deepcopy(pe.trans2embed)})
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
    assert_not_dap(sd, f"cache_tokens --head {ckpt}")   # g<NAME> is the CLS embedding of the point tower
    mapped = {}
    for k, v in sd.items():
        if not k.startswith("point_encoder."):
            continue
        kk = k[len("point_encoder."):]
        if kk.startswith("visual.blocks."):
            parts = kk.split(".")
            b = int(parts[2])
            assert b >= nf, f"checkpoint has a frozen block: {k}"
            mapped["blocks." + str(b - nf) + "." + ".".join(parts[3:])] = v
        elif kk.startswith("visual.norm."):
            mapped["norm." + kk[len("visual.norm."):]] = v
        elif kk.startswith("visual.fc_norm."):
            mapped["fc_norm." + kk[len("visual.fc_norm."):]] = v
        elif kk.startswith("trans2embed."):
            mapped["proj." + kk[len("trans2embed."):]] = v
        else:
            raise RuntimeError(f"unexpected point-tower tensor in checkpoint: {k}")
    missing, unexpected = head.load_state_dict(mapped, strict=False)
    params = {n for n, _ in head.named_parameters()}
    if unexpected or set(missing) & params:
        raise RuntimeError(f"head mismatch: missing params {sorted(set(missing) & params)[:5]}, "
                           f"unexpected {unexpected[:5]}")
    return head.eval()


def run_head(x, blocks, norm, fc_norm, proj):
    for blk in blocks:
        x = blk(x)
    x = fc_norm(norm(x))
    return proj(x[:, 0]), x


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "daer.yaml"))
    ap.add_argument("--root", default=str(env_dir("DAER_DATA") / "corpus"))
    ap.add_argument("--split", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--head", action="append", default=[], metavar="NAME=CKPT",
                    help="point-tower checkpoint (no DAP) -> field g<NAME>; repeatable")
    ap.add_argument("--n-tok", type=int, default=64)
    ap.add_argument("--k-nn", type=int, default=8)
    ap.add_argument("--mid-block", type=int, default=24, help="trunk block of the intermediate token level tokm")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--flush-every", type=int, default=50)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()

    rank, world, dev = dist_setup()
    name = args.split
    od = Path(args.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    ds = PackedPointText(args.root, args.split, n_points=10000)
    n, T = len(ds), args.n_tok
    heads = dict(h.split("=", 1) for h in args.head)
    assert "u" not in heads, "field gu is the Uni3D-g embedding"
    fields = {"tok": ((n, T, 1024), np.float16), "tokm": ((n, T, 1024), np.float16),
              "ctr": ((n, T, 3), np.float16), "gu": ((n, 1024), np.float16),
              **{f"g{hn}": ((n, 1024), np.float16) for hn in heads}}
    if rank == 0:
        for f, (shape, dt) in fields.items():
            p = od / f"{name}.{f}.npy"
            if not p.exists():
                np.lib.format.open_memmap(p, mode="w+", dtype=dt, shape=shape).flush()
        (od / f"{name}.meta.json").write_text(json.dumps(
            {"split": args.split, "n": n, "n_tok": T, "k_nn": args.k_nn, "mid_block": args.mid_block,
             "heads": sorted(heads), "fields": list(fields)}, indent=1))
    barrier()
    mm = {f: np.load(od / f"{name}.{f}.npy", mmap_mode="r+") for f in fields}
    for f, (shape, _) in fields.items():
        assert mm[f].shape == shape, (f, mm[f].shape, shape)

    module, _ = load_model(args.config, None, args.overrides, dev)
    pe = module.point_encoder
    nf = pe.cfg.n_frozen_blocks
    assert 0 < args.mid_block <= nf, "tokm comes from the shared frozen trunk"
    dheads = {hn: load_head(pe, ck).to(dev) for hn, ck in heads.items()}

    lo, hi = n * rank // world, n * (rank + 1) // world
    prog = od / f"{name}.progress.r{rank}of{world}"
    done = int(prog.read_text()) if prog.exists() else lo
    print(f"[cache] rank {rank}: rows {lo}-{hi}, resume at {done}", flush=True)
    dl = DataLoader(Subset(ds, range(done, hi)), batch_size=args.batch_size, num_workers=args.workers,
                    collate_fn=_collate_points, pin_memory=True)
    cur, nb = done, 0
    with torch.no_grad():
        for pts in dl:
            pts = pts.to(dev, non_blocking=True)
            xyz, rgb = pts[..., :3].contiguous(), pts[..., 3:6].contiguous()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                center, x = pe._stem(xyz, rgb)
                for bi, blk in enumerate(pe.visual.blocks[:nf]):
                    x = blk(x)
                    if bi + 1 == args.mid_block:
                        xm = x
                gu, xu = run_head(x, pe.visual.blocks[nf:], pe.visual.norm, pe.visual.fc_norm, pe.trans2embed)
                tok = torch.cat([pe.trans2embed(xu[:, 1:]),
                                 pe.trans2embed(pe.visual.fc_norm(pe.visual.norm(xm))[:, 1:])], -1)
                gh = {hn: run_head(x, h["blocks"], h["norm"], h["fc_norm"], h["proj"])[0] for hn, h in dheads.items()}
            # one FPS + kNN grouping for both levels (max-pool is per channel)
            ctr, ptok = cluster_pool(center.float(), tok.float(), T, args.k_nn)
            sl = slice(cur, cur + pts.size(0))
            mm["tok"][sl] = ptok[..., :1024].half().cpu().numpy()
            mm["tokm"][sl] = ptok[..., 1024:].half().cpu().numpy()
            mm["ctr"][sl] = ctr.half().cpu().numpy()
            mm["gu"][sl] = F.normalize(gu.float(), dim=-1).half().cpu().numpy()
            for hn, g in gh.items():
                mm[f"g{hn}"][sl] = F.normalize(g.float(), dim=-1).half().cpu().numpy()
            cur += pts.size(0)
            nb += 1
            if nb % args.flush_every == 0:
                for m in mm.values():
                    m.flush()
                prog.write_text(str(cur))
                print(f"[cache] rank {rank}: {cur - lo}/{hi - lo}", flush=True)
    for m in mm.values():
        m.flush()
    prog.write_text(str(cur))
    assert cur == hi, (cur, hi)
    barrier()
    if rank == 0:
        (od / f"{name}.DONE").write_text(str(n))
        print(f"[cache] {name}: {n} objects done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
