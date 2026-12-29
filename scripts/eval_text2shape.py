#!/usr/bin/env python
"""Text2Shape retrieval (ShapeNet chairs + tables, test split; protocol in daer.eval.text2shape).

    python scripts/eval_text2shape.py --config configs/daer.yaml [--ckpt CKPT] \
        [--t2s-dir $DAER_DATA/text2shape/shapenet] [--csv $DAER_DATA/text2shape/captions.tablechair.csv] \
        [--clouds $DAER_DATA/text2shape/p2w.test.npz] --out-dir OUT [--emb-dir EMB] [overrides]

Gallery: the Text2Shape test shapes with a Parts2Words point cloud (1,429 shapes, ``scripts/prepare_p2w_clouds.py``)
and all their raw ``captions.tablechair.csv`` descriptions (7,129 captions), one joint chair + table gallery, both
directions (text -> shape, shape -> text). ``--ckpt`` omitted = the towers of the config (Uni3D-g + EVA02-E-14-plus).

Shapes are embedded with ``DAER.encode_points`` (fp32, batches of 32; ``--n-points`` 10,000 xyz + rgb points per
cloud, :class:`daer.eval.text2shape.NpzClouds`), captions with the text tower; the metrics are computed on these fp32
embeddings. With ``--emb-dir`` the embeddings are also saved as float16 ``EMB/shapes.npy`` (gallery order) and
``EMB/texts.npy`` (caption order); an embedding file that already exists is read instead of computed, and when both
exist no model is loaded (``--config`` may then be omitted).

Outputs in ``--out-dir``:
  ``text2shape.json``  ``{"config", "ckpt", "n_shapes", "n_captions", "T2S": {"RR@1", "RR@5", "NDCG@5", "MRR"},
                       "S2T": {...}}`` (%; :func:`daer.eval.text2shape.retrieval_metrics`)
  ``rankings.npz``     ``t2s`` (n_captions, 10) top-10 shape indices per caption, ``s2t`` (n_shapes, 10) top-10
                       caption indices per shape, ``caption_shape`` (n_captions,) shape index of each caption
  ``shape_ids.txt``    ``<synset>_<model_id>`` of the gallery shapes, one per line (shape index order)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import torch

from daer.eval.common import dist_setup, embed_texts, load_model, save_npy
from daer.eval.text2shape import NpzClouds, rankings, retrieval_metrics, split_protocol
from daer.paths import env_dir


@torch.no_grad()
def embed_shapes(module, clouds: NpzClouds, uids, device, batch_size: int = 32) -> torch.Tensor:
    """(n, D) fp32 3D embeddings of ``uids``; the cloud of ``uids[i]`` is read with ``clouds.get(uid, i)``."""
    out = []
    for s in range(0, len(uids), batch_size):
        pts = np.stack([clouds.get(u, s + j) for j, u in enumerate(uids[s:s + batch_size])])
        out.append(module.encode_points(torch.from_numpy(pts).to(device), levels=False)["global"].float().cpu())
    return torch.cat(out)


def main() -> int:
    t2s = env_dir("DAER_DATA") / "text2shape"
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="model config (not needed when --emb-dir holds both embeddings)")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--t2s-dir", default=str(t2s / "shapenet"),
                    help="Text2Shape dir with processed_captions_<split>.p and shapenet.json")
    ap.add_argument("--csv", default=str(t2s / "captions.tablechair.csv"))
    ap.add_argument("--clouds", default=str(t2s / "p2w.test.npz"))
    ap.add_argument("--n-points", type=int, default=10000)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--emb-dir", default=None)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()

    clouds = NpzClouds(args.clouds, args.n_points)
    uids, caps = split_protocol(args.t2s_dir, args.csv, clouds, "test")
    t_shape = np.array([si for si, _ in caps], np.int64)
    emb = Path(args.emb_dir) if args.emb_dir else None
    _, _, dev = dist_setup()
    model = []

    def module():  # loaded only when an embedding has to be computed
        if not model:
            if args.config is None:
                raise SystemExit("[eval_text2shape] --config is required to compute embeddings")
            model.append(load_model(args.config, args.ckpt, args.overrides, dev)[0])
        return model[0]

    if emb is not None and (emb / "shapes.npy").exists():
        S = torch.from_numpy(np.load(emb / "shapes.npy").astype(np.float32))
        assert len(S) == len(uids), (S.shape, len(uids))
    else:
        S = embed_shapes(module(), clouds, uids, dev)
        if emb is not None:
            save_npy(emb / "shapes.npy", S.numpy().astype(np.float16))
    if emb is not None and (emb / "texts.npy").exists():
        T = torch.from_numpy(np.load(emb / "texts.npy").astype(np.float32))
        assert len(T) == len(caps), (T.shape, len(caps))
    else:
        T = torch.from_numpy(embed_texts(module(), [t for _, t in caps], dev))
        if emb is not None:
            save_npy(emb / "texts.npy", T.numpy().astype(np.float16))

    res = retrieval_metrics(S, T, t_shape)
    print(f"text2shape n={res['n_shapes']}/{res['n_captions']}",
          "S2T", " ".join(f"{res['S2T'][m]:.2f}" for m in ("RR@1", "RR@5", "NDCG@5")),
          "T2S", " ".join(f"{res['T2S'][m]:.2f}" for m in ("RR@1", "RR@5", "NDCG@5")), flush=True)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "text2shape.json").write_text(json.dumps({"config": args.config, "ckpt": args.ckpt, **res}, indent=1))
    np.savez(out / "rankings.npz", **rankings(S, T, k=10), caption_shape=t_shape.astype(np.int32))
    (out / "shape_ids.txt").write_text("\n".join(uids) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
