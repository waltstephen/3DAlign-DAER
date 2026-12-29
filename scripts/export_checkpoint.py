#!/usr/bin/env python
"""Export a training checkpoint to the weights-only checkpoint format of the released model.

    python scripts/export_checkpoint.py --ckpt runs/daer/ckpt/last.ckpt --out checkpoints/daer.ckpt

The output holds ``state_dict`` (the tensors a DAER training checkpoint stores: trainable point-tower blocks, norms
and projection, the DAP pooling including its policy calibration ``C``, HAF and the logit scale) and
``hyper_parameters`` (the ``DAERConfig`` of the run, as a plain dict); optimizer, scheduler, loop and callback states
are dropped. It loads with ``DAER.load_trainable`` / ``daer.eval.common.load_model``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch


def _plain(x):
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    return x


def export(src: str, dst: str) -> dict:
    ck = torch.load(src, map_location="cpu", weights_only=False)
    out = {"state_dict": {k: v.detach().clone() for k, v in ck["state_dict"].items()},
           "hyper_parameters": _plain(ck["hyper_parameters"])}
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, dst)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="training checkpoint (ckpt/last.ckpt)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = export(args.ckpt, args.out)
    n = sum(v.numel() for v in out["state_dict"].values())
    print(f"{args.out}: {len(out['state_dict'])} tensors, {n / 1e6:.1f}M values", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
