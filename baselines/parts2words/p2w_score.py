#!/usr/bin/env python
"""Score a Parts2Words checkpoint (official code, EMD part-word matching) on Text2Shape retrieval.

    python baselines/parts2words/p2w_score.py --repo <Parts2Words clone> --config <yaml> \
        --ckpt checkpoint_<e>.pth.tar --pairs <pairs.json> --out-dir OUT [--workers 16]

``--pairs`` (``p2w_pairs.py``): {"name", "pairs": [[uid, p2w_tokens, description], ...]} in protocol order (shapes =
first appearance of uid, captions = list order). Shapes are the ``shapenetv2_level_1.pkl`` clouds of the
Parts2Words data release. Encoding follows the official ``evals/eval.py::encode_data`` (PointNet -> point2part ->
forward_emb -> mask_emb, one item per (shape, caption) pair, 2,500 points drawn with replacement, colour - 0.5,
captions ``<start> w.. <end>``; the first item of each shape gives its part embeddings). Score = the official
``get_emd_score``: cost 1 - relu(part . word), uniform weights over parts and words, ``cv2.EMD(DIST_USER)``,
score = -EMD, computed in a fork pool. Writes the Text2Shape result files (``result_files``) with
``select_score_ndcg_sum`` = S2T NDCG@5 + T2S NDCG@5 (the official checkpoint criterion).
"""
from __future__ import annotations

import argparse
import importlib
import json
import multiprocessing as mp
import os
import pickle
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1] / "src")]

import numpy as np
import torch

from result_files import sha256, text2shape_from_scores

_CAP = None      # list of (L_i, D) float32 word embeddings (shared with the fork pool)
_IMG = None      # list of (k_i, D) float32 part embeddings


def _emd_row(i: int) -> np.ndarray:
    import cv2

    im = _IMG[i]
    w1 = np.full((len(im), 1), 1.0 / len(im), np.float32)
    out = np.empty(len(_CAP), np.float32)
    for j, c in enumerate(_CAP):
        cost = 1.0 - np.maximum(im @ c.T, 0.0)
        w2 = np.full((len(c), 1), 1.0 / len(c), np.float32)
        out[j] = -cv2.EMD(w1, w2, cv2.DIST_USER, cost.astype(np.float32))[0]
    return out


def main() -> int:
    global _CAP, _IMG
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    argv, sys.argv = sys.argv, [sys.argv[0], "--config", args.config]   # the repo parses --config at import time
    sys.path.insert(0, args.repo)
    from utils.config import cfg_match as cfg

    M = importlib.import_module(cfg.models)
    data_mod = importlib.import_module(cfg.dataloader)
    sys.argv = argv

    vj = json.load(open(os.path.join(cfg.shapenet_path, "vocab", "shapenet.json")))
    w2i = dict(vj["word_to_idx"])
    for w in ("<start>", "<end>"):        # data.add_vocab order
        w2i[w] = len(vj["idx_to_word"]) + 1
        vj["idx_to_word"][str(w2i[w])] = w
    cfg.vocab_size = len(vj["word_to_idx"]) + 3
    clouds = pickle.load(open(os.path.join(cfg.shapenet_path, cfg.pkl_path), "rb"))

    spec = json.load(open(args.pairs))
    pairs = spec["pairs"]
    uids, sidx, cap_shape = [], {}, []
    for uid, _, _ in pairs:
        if uid not in sidx:
            sidx[uid] = len(uids)
            uids.append(uid)
        cap_shape.append(sidx[uid])
    cap_shape = np.asarray(cap_shape)
    n_s, n_c = len(uids), len(pairs)
    print(f"[p2w] {spec.get('name')}: {n_s} shapes, {n_c} captions", flush=True)

    model = M.SCAN(cfg)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    model.val_start()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    def item(k):
        uid, toks, _ = pairs[k]
        xyz, _, seg = clouds[uid.split("_", 1)[-1]][:3]
        ch = np.random.choice(seg.shape[0], cfg.num_points, replace=True)
        x = np.array(xyz[ch], np.float32)
        x[:, 3:] = x[:, 3:] - 0.5
        cap = torch.as_tensor([w2i["<start>"]] + [w2i[t] for t in toks] + [w2i["<end>"]], dtype=torch.long)
        return torch.from_numpy(x), cap, torch.from_numpy(np.asarray(seg[ch])).long(), k, uid

    img, cap = [None] * n_s, [None] * n_c
    t0 = time.time()
    with torch.no_grad():
        for b in range(0, n_c, args.batch_size):
            batch = data_mod.collate_fn([item(k) for k in range(b, min(n_c, b + args.batch_size))])
            shapes = batch["shapes"].cuda()
            sem_pred, point_embed, _ = model.forward_pointnet(shapes)
            if model.precomp_enc_type == "rgb":
                point_embed = torch.cat((point_embed, shapes[:, :, -3:]), dim=-1)
            part_emb, k_part = model.point2part(point_embed, sem_pred.argmax(-1))
            img_emb, cap_emb, cap_len = model.forward_emb(part_emb, batch["captions"].cuda(), batch["lengths"])
            img_emb = model.mask_emb(img_emb, k_part)
            for j, k in enumerate(batch["ids"]):
                cap[k] = cap_emb[j, : int(cap_len[j])].float().cpu().numpy()
                s = cap_shape[k]
                if img[s] is None:                     # del_repeat: first item of each shape
                    img[s] = img_emb[j, : int(k_part[j])].float().cpu().numpy()
    print(f"[p2w] encoded in {time.time() - t0:.0f}s", flush=True)

    _IMG, _CAP = img, cap
    t0 = time.time()
    with mp.get_context("fork").Pool(args.workers) as pool:
        S = np.stack(pool.map(_emd_row, range(n_s), chunksize=4))
    print(f"[p2w] EMD {n_s}x{n_c} in {time.time() - t0:.0f}s", flush=True)

    meta = {"model": "Parts2Words", "pairs": spec.get("name"), "checkpoint": Path(args.ckpt).name,
            "checkpoint_epoch": int(ck.get("epoch", -1)), "checkpoint_sha256": sha256(args.ckpt), "seed": args.seed,
            "score": "-EMD (part / word embeddings, official get_emd_score)"}
    r = text2shape_from_scores(S.T, cap_shape, uids, args.out_dir, meta)
    r["select_score_ndcg_sum"] = r["S2T"]["NDCG@5"] + r["T2S"]["NDCG@5"]
    (Path(args.out_dir) / "text2shape.json").write_text(json.dumps(r, indent=1))
    print(json.dumps({d: {k: round(v, 2) for k, v in r[d].items()} for d in ("S2T", "T2S")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
