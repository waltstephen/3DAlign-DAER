#!/usr/bin/env python
"""SCA3D (authors' checkpoint) on Text2Shape retrieval (Table 2): caption x shape scores with the official code,
then the Text2Shape metrics of ``daer.eval.text2shape``.

    python baselines/sca3d/export.py --sca3d <patched SCA3D copy> --config <yaml> --ckpt <checkpoint> \
        --t2s-dir <shapenet dir> --csv captions.tablechair.csv --clouds p2w.test.npz --out-dir OUT

Scores are SCA3D's similarity ``-EMD`` (``SCA3D.evals.eval.emd_score`` over the part embeddings: PointNet
segmentation -> point2part with the predicted segmentation -> EncoderRGB, masked; and the bi-GRU word embeddings;
shards of 128 as in the official ``validate``). Shapes = ``split_protocol`` uids (Text2Shape test shapes with a
Parts2Words cloud) read from the Parts2Words ``shapenetv2_level_1.pkl`` with the official evaluation sampling
(``np.random.choice(n, num_points, replace=True)`` after ``np.random.seed(seed)``, colour - 0.5, shapes in protocol
order); captions = the raw CSV descriptions mapped to SCA3D's vocabulary by ``t2s_tokens.convert`` with
``<start>``/``<end>`` as in ``PrecompDataset``.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sca3d", required=True, help="patched SCA3D working copy (patch.py)")
    ap.add_argument("--config", required=True, help="SCA3D yaml (MATCHING section used)")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--t2s-dir", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--clouds", required=True, help="p2w.test.npz (defines the protocol's shape set)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--code-commit", default="", help="SCA3D commit of the working copy (recorded)")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    t0 = time.time()
    out_dir = str(Path(args.out_dir).resolve())

    sys.path[:0] = [args.sca3d, str(HERE.parent), str(HERE.parents[1] / "src")]
    os.chdir(args.sca3d)
    argv, sys.argv = sys.argv, [sys.argv[0], "--config", args.config]
    import numpy as np
    import torch
    from utils.config import cfg_match as opt  # parses sys.argv
    from utils.common_tools import set_seed
    from SCA3D.models import model as model_module
    from SCA3D.evals import eval as eval_module

    from daer.eval.text2shape import NpzClouds, split_protocol
    from result_files import sha256, text2shape_from_scores
    from t2s_tokens import convert
    sys.argv = argv
    set_seed(args.seed)  # official seeding helper (also sets the cudnn flags of train / val)

    vocab_path = os.path.join(opt.shapenet_path, "vocab", "shapenet.json")
    vjs = json.load(open(vocab_path))
    w2i, i2w = dict(vjs["word_to_idx"]), dict(vjs["idx_to_word"])
    opt.vocab_size = len(w2i) + 3
    for w in ("<start>", "<end>"):  # data.add_vocab
        idx = len(i2w) + 1
        i2w[idx] = w
        w2i[w] = idx
    with open(os.path.join(opt.shapenet_path, opt.pkl_path), "rb") as fh:
        pkl = pickle.load(fh)

    uids, cap_pairs = split_protocol(args.t2s_dir, args.csv, NpzClouds(args.clouds))
    keys = [u.split("_", 1)[1] for u in uids]
    assert all(k in pkl for k in keys), "a protocol shape has no Parts2Words cloud"
    caps = [t for _, t in cap_pairs]
    t_lab = np.array([i for i, _ in cap_pairs], dtype=np.int64)
    assert set(t_lab.tolist()) == set(range(len(uids))), "a protocol shape has no caption"
    words, tok_stats = convert([keys[i] for i in t_lab], caps, vjs)
    toks = [[w2i["<start>"]] + [w2i[w] for w in ws] + [w2i["<end>"]] for ws in words]
    print(f"{len(uids)} shapes, {len(caps)} captions; tokens {json.dumps(tok_stats)}", flush=True)

    model = model_module.SCA3D(opt)
    K = model.max_k_part
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    model.val_start()

    # shapes: official test-time sampling, PointNet seg -> parts -> EncoderRGB
    np.random.seed(args.seed)
    img_embs = np.zeros((len(uids), K, opt.embed_size))
    k_parts = [0] * len(uids)
    with torch.no_grad():
        for a in range(0, len(uids), args.batch):
            pts = []
            for k in keys[a:a + args.batch]:
                xyz, _, seg = pkl[k]
                x = xyz[np.random.choice(seg.shape[0], opt.num_points, replace=True)]
                x[:, 3:] = x[:, 3:] - 0.5
                pts.append(torch.from_numpy(x).float())
            shapes = torch.stack(pts).cuda()
            sem_pred, point_embed, _ = model.forward_pointnet(shapes)
            if model.precomp_enc_type == "rgb":
                point_embed = torch.cat((point_embed, shapes[:, :, -3:]), dim=-1)
            part_emb, k_part = model.point2part(point_embed, sem_pred.argmax(-1))
            img_emb = model.mask_emb(model.img_enc(part_emb), k_part)
            img_embs[a:a + len(pts), :max(k_part), :] = img_emb.cpu().numpy()
            k_parts[a:a + len(pts)] = k_part

    # captions: vocabulary ids with <start>/<end>, bi-GRU (batches sorted by length like collate_fn)
    max_n_word = max(len(t) for t in toks)
    cap_embs = np.zeros((len(toks), max_n_word, opt.embed_size))
    cap_lens = [0] * len(toks)
    with torch.no_grad():
        for a in range(0, len(toks), args.batch):
            ids = sorted(range(a, min(a + args.batch, len(toks))), key=lambda i: len(toks[i]), reverse=True)
            lengths = [len(toks[i]) for i in ids]
            tgt = torch.zeros(len(ids), max(lengths), dtype=torch.long)
            for r, i in enumerate(ids):
                tgt[r, :lengths[r]] = torch.as_tensor(toks[i])
            cap_emb, cap_len = model.txt_enc(tgt.cuda(), lengths)
            cap_embs[ids, :max(lengths), :] = cap_emb.cpu().numpy()
            for r, i in enumerate(ids):
                cap_lens[i] = int(cap_len[r])

    # official EMD scoring in shards of 128: d[shape, caption] = -EMD
    d = eval_module.emd_score(img_embs, cap_embs, cap_lens, k_parts, opt, shard_size=128)
    sim = np.ascontiguousarray(d.T.astype(np.float32))
    meta = {"model": "SCA3D", "checkpoint": Path(args.ckpt).name, "checkpoint_sha256": sha256(args.ckpt),
            "checkpoint_epoch": int(ck.get("epoch", -1)), "code_commit": args.code_commit,
            "score": "-EMD (official eval.emd_score, shard 128)", "seed": args.seed, "tokenisation": tok_stats}
    r = text2shape_from_scores(sim, t_lab, uids, out_dir, meta)
    print(json.dumps({k: r[k] for k in ("S2T", "T2S")}), f"({time.time() - t0:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
