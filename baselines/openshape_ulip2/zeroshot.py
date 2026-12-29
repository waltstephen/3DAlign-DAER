#!/usr/bin/env python
"""Zero-shot classification (Table 1) of OpenShape-PointBERT, OpenShape-SparseConv and ULIP-2, and their
Objaverse-LVIS embeddings for the few-shot probe.

    python baselines/openshape_ulip2/zeroshot.py --model openshape_pointbert --repo <OpenShape_code> \
        --ckpt model.pt --clip-weights open_clip_pytorch_model.bin --data-root $DAER_DATA/test_datasets \
        --out-dir $DAER_RESULTS/baselines/openshape_pointbert/zeroshot --emb-dir <dir>

Test sets, class names, prompt ensemble and metric are those of ``scripts/eval_zeroshot.py`` (Uni3D ``labels.json``
+ ``templates.json['modelnet40_64']``, instance top-1/3/5); points are fed in each model's official input convention
(``encoders.CONVENTIONS``) and the class prompts are encoded by the model's own text tower (OpenCLIP ViT-bigG-14).
Writes ``zeroshot.json`` + ``<set>.top5.npy`` / ``<set>.labels.npy`` to ``--out-dir`` and ``lvis.npy`` (fp16
embeddings) to ``--emb-dir``.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[1] / "src")]

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from daer.data.uni3d_eval import build_eval_dataset
from daer.eval.zeroshot import LABEL_KEYS, META_DIR, PROMPT
from encoders import CONVENTIONS, OPENCLIP_BIGG, ConventionDataset, OpenCLIPText, build_baseline
from result_files import git_head, sha256, write_zeroshot, zeroshot_set


def _points(batch):
    return torch.stack([x[0] for x in batch])


@torch.no_grad()
def embed(model, ds, dev, bs: int, workers: int) -> np.ndarray:
    out = []
    for pts in DataLoader(ds, batch_size=bs, num_workers=workers, collate_fn=_points, pin_memory=True):
        pts = pts.to(dev, non_blocking=True)
        out.append(model.encode_points(pts[..., :3].contiguous(), pts).cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def class_text(text_model, names, templates) -> np.ndarray:
    """Prompt ensembling: mean of L2-normalised template embeddings, renormalised."""
    out = []
    for c in names:
        e = F.normalize(text_model([t.format(c) for t in templates]), dim=-1).mean(0)
        out.append(F.normalize(e, dim=0).cpu())
    return torch.stack(out).numpy()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(CONVENTIONS))
    ap.add_argument("--repo", required=True, help="official code clone (OpenShape_code or ULIP)")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--clip-weights", required=True, help="OpenCLIP ViT-bigG-14 laion2b_s39b_b160k checkpoint")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--datasets", nargs="+", default=["lvis", "mn40", "sonn"])
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--emb-dir", required=True)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.model.startswith("openshape"):  # OpenShape's FPS (dgl.geometry.farthest_point_sampler) starts randomly
        import dgl

        dgl.seed(args.seed)
    dev = torch.device("cuda")
    model = build_baseline(args.model, args.repo, args.ckpt).to(dev)
    text_model = OpenCLIPText(OPENCLIP_BIGG, args.clip_weights).to(dev)
    labels = json.load(open(META_DIR / "labels.json"))
    templates = json.load(open(META_DIR / "templates.json"))[PROMPT]
    rows = {}
    for name in args.datasets:
        ds = build_eval_dataset(name, args.data_root)
        conv = CONVENTIONS[args.model][name]
        emb = embed(model, ConventionDataset(ds, seed=args.seed, **conv) if conv else ds, dev, args.batch_size,
                    args.workers)
        text = class_text(text_model, labels[LABEL_KEYS[name]], templates)
        logits = F.normalize(torch.from_numpy(emb).float(), dim=-1) @ F.normalize(torch.from_numpy(text).float(),
                                                                                 dim=-1).T
        target = ds.targets()
        metrics, top5 = zeroshot_set(logits, target)
        rows[name] = (metrics, top5, target)
        print(name, json.dumps(metrics), flush=True)
        if name == "lvis":
            Path(args.emb_dir).mkdir(parents=True, exist_ok=True)
            np.save(Path(args.emb_dir) / "lvis.npy", emb.astype(np.float16))
    write_zeroshot(args.out_dir, rows, {
        "model": args.model, "checkpoint": Path(args.ckpt).name, "checkpoint_sha256": sha256(args.ckpt),
        "code": {"repo": Path(args.repo).name, "commit": git_head(args.repo)},
        "text_tower": f"OpenCLIP {OPENCLIP_BIGG} laion2b_s39b_b160k", "prompt": PROMPT,
        "input_convention": CONVENTIONS[args.model], "seed": args.seed})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
