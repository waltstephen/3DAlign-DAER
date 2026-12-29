#!/usr/bin/env python
"""Zero-shot 3D classification on Objaverse-LVIS / ModelNet40 / ScanObjectNN (Uni3D protocol, daer.eval.zeroshot).

    [torchrun --nproc-per-node N] python scripts/eval_zeroshot.py --config configs/daer.yaml [--ckpt CKPT] \
        [--data-root $DAER_DATA/test_datasets] --out-dir OUT [--emb-dir EMB] [--datasets lvis mn40 sonn] [overrides]

``--ckpt`` omitted = the Uni3D-g tower of the config. Writes ``OUT/zeroshot.json``
(``{"config", "ckpt", "prompt", "results": {set: {"n", "top1", "top3", "top5"}}}``, accuracies in %) and per object
``OUT/<set>.top5.npy`` (int32 top-5 class ids of the fp32 logits) and ``OUT/<set>.labels.npy`` (int32 class ids);
with ``--emb-dir`` also the 3D embeddings ``EMB/<set>.npy`` (float16; input of scripts/eval_fewshot.py).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import torch

from daer.data.uni3d_eval import build_eval_dataset
from daer.eval.common import class_text_embeddings, dist_setup, embed_points, load_model, save_npy
from daer.eval.zeroshot import META_DIR, PROMPT, class_names_and_templates, topk_acc
from daer.paths import env_dir


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--data-root", default=str(env_dir("DAER_DATA") / "test_datasets"))
    ap.add_argument("--meta-dir", default=str(META_DIR))
    ap.add_argument("--datasets", nargs="+", default=["lvis", "mn40", "sonn"])
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--amp", action="store_true", help="bf16 autocast (default: fp32 / TF32 as Uni3D)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--emb-dir", default=None)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()

    rank, world, dev = dist_setup()
    module, _ = load_model(args.config, args.ckpt, args.overrides, dev)
    out = Path(args.out_dir)
    tmp = Path(args.emb_dir or args.out_dir)      # multi-rank slices are written here
    tmp.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in args.datasets:
        ds = build_eval_dataset(name, args.data_root)
        emb = embed_points(module, ds, dev, batch_size=args.batch_size, workers=args.workers,
                           rank=rank, world=world, out_prefix=str(tmp / name), amp=args.amp)
        if rank != 0:
            continue
        target = ds.targets()
        labels, templates = class_names_and_templates(name, args.meta_dir, args.prompt)
        text = class_text_embeddings(module, labels, templates, dev)
        pe = torch.from_numpy(emb).float()
        pe = pe / pe.norm(dim=-1, keepdim=True)
        logits = pe @ torch.from_numpy(text).float().T
        results[name] = {"n": len(ds), **topk_acc(logits, torch.from_numpy(target))}
        print(name, json.dumps(results[name]), flush=True)
        save_npy(out / f"{name}.top5.npy", logits.topk(5, dim=-1).indices.numpy().astype(np.int32))
        save_npy(out / f"{name}.labels.npy", target.astype(np.int32))
        if args.emb_dir:
            save_npy(Path(args.emb_dir) / f"{name}.npy", emb.astype(np.float16))
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        (out / "zeroshot.json").write_text(json.dumps({"config": args.config, "ckpt": args.ckpt, "prompt": args.prompt,
                                                       "results": results}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
