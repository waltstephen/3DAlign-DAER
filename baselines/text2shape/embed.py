#!/usr/bin/env python
"""Embed the protocol's shapes and captions with the Text2Shape (Chen et al. 2018) LBA1 encoder pair released in
``text2shape-data.zip`` (``shapenet/models/encoders/model.ckpt-7500``), with the official TensorFlow 1 code
(github kchen92/text2shape). Runs in the TensorFlow 1.15 environment:

    python baselines/text2shape/embed.py --repo <text2shape clone> --ckpt <shapenet>/models/encoders/model.ckpt-7500 \
        --inputs inputs.npz --data-dir <shapenet> --voxel-dir <nrrd_256_filter_div_32_solid> \
        --csv captions.tablechair.csv --out-dir <emb dir> \
        [--check-pickle <shapenet>/shapenet-embeddings/text_embeddings_test.p]

The graph is the one of the official test path (``main.py --test``: ``models.load_model('LBA1')(train inputs, False)``
+ ``LBASolver`` + ``restore_checkpoint``; test settings BATCH_SIZE 1, N_CAPTIONS_PER_MODEL 1, AUGMENT_MAX 0) with
the model flags of the README (``--dataset shapenet --lba_mode MM --visit_weight 0.25 --lba_unnormalize``).
Minibatches go through ``LBA.forward_pass`` in the layout of the official validation generators: shapes = official
``load_voxel`` (coloured 32^3 RGBA nrrd) with a caption batch, captions = word-id rows with an all-zero voxel batch.
Embeddings are the raw ``encoder_output`` (unnormalised; retrieval uses cosine similarity).
``--check-pickle``: re-embeds captions of the embeddings shipped in the same zip and records their agreement.
Writes ``shapes.npy`` (n_shapes, 128), ``texts.npy`` (n_captions, 128) and ``embed_meta.json``.
"""
from __future__ import absolute_import, division, print_function

import argparse
import json
import os
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--data-dir", required=True, help="text2shape-data/shapenet (processed captions, shapenet.json)")
    ap.add_argument("--voxel-dir", required=True, help="nrrd_256_filter_div_32_solid")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--check-pickle", default=None)
    ap.add_argument("--check-n", type=int, default=2000)
    args = ap.parse_args()

    sys.path.insert(0, args.repo)
    import tensorflow as tf
    from lib.config import cfg, cfg_from_list
    from lib.preprocess import load_voxel
    from lib.solver_encoder import LBASolver
    import lib.utils as utils
    import models

    d = args.data_dir
    cfg_from_list([
        "CONST.DATASET", "shapenet", "NETWORK", "LBA1", "CONST.BATCH_SIZE", 1, "LBA.N_CAPTIONS_PER_MODEL", 1,
        "TRAIN.AUGMENT_MAX", 0, "LBA.MODEL_TYPE", "MM", "LBA.TEST_MODE", "shape", "LBA.VISIT_WEIGHT", 0.25,
        "LBA.NORMALIZE", False,
        "DIR.RGB_VOXEL_PATH", os.path.join(args.voxel_dir, "%s", "%s.nrrd"),
        "DIR.RAW_CAPTION_CSV", args.csv,
        "DIR.PROBLEMATIC_NRRD_PATH",
        os.path.join(d, "problematic_nrrds_shapenet_unverified_256_filtered_div_with_err_textures.p"),
        "DIR.JSON_PATH", os.path.join(d, "shapenet.json"),
        "DIR.TRAIN_DATA_PATH", os.path.join(d, "processed_captions_train.p"),
        "DIR.VAL_DATA_PATH", os.path.join(d, "processed_captions_val.p"),
        "DIR.TEST_DATA_PATH", os.path.join(d, "processed_captions_test.p"),
        "DIR.CKPT_PATH", args.ckpt, "DIR.LOG_PATH", args.out_dir,
    ])
    if not os.path.isdir(args.out_dir):
        os.makedirs(args.out_dir)
    inp = np.load(args.inputs)
    uids = [str(u) for u in inp["uids"]]
    cap_ids = inp["cap_ids"].astype(np.int32)
    cat_of = {}  # model id -> category value as stored in the official caption tuples
    for tup in utils.open_pickle(cfg.DIR.TEST_DATA_PATH)["caption_tuples"]:
        cat_of[tup[2]] = tup[1]
    B = cfg.CONST.BATCH_SIZE
    with tf.Graph().as_default() as g:
        train_inputs = utils.open_pickle(cfg.DIR.TRAIN_DATA_PATH)  # main.py builds the net on the train dict
        assert cap_ids.shape[1] == train_inputs["max_caption_length"], (cap_ids.shape, train_inputs["max_caption_length"])
        net = models.load_model("LBA1")(train_inputs, False)
        solver = LBASolver(net, g, False)
        with tf.Session() as sess:
            solver.restore_checkpoint(sess)
            # the text branch runs in every forward pass and needs a non-empty row: as in the official shape-mode
            # test process, a shape batch carries the first caption of the shape (its text output is discarded)
            first_cap = {}
            for r, si in enumerate(inp["cap_shape"]):
                first_cap.setdefault(int(si), r)
            shp = []
            for s in range(0, len(uids), B):
                part = uids[s:s + B]
                mids = [u.split("_", 1)[1] for u in part]
                cats = [cat_of[m] for m in mids]
                vox = np.zeros([B, 32, 32, 32, 4], np.float32)
                for j, m in enumerate(mids):
                    vox[j] = load_voxel(cats[j], m)
                cats = cats + [cats[0]] * (B - len(part))
                rows = cap_ids[[first_cap.get(s + j, 0) for j in range(len(part))]]
                rows = np.vstack([rows] + [rows[:1]] * (B - len(part)))
                mb = {"raw_embedding_batch": rows, "voxel_tensor_batch": vox, "caption_label_batch": np.arange(B),
                      "category_list": cats, "model_list": mids, "test_queue": True}
                shp.append(net.forward_pass(sess, mb)["shape_encoder"]["encoder_output"][:len(part)])
            zeros = np.zeros([B, 32, 32, 32, 4], np.float32)

            def embed_texts(ids, mids_all, cats_all):
                out = []
                for s in range(0, len(ids), B):
                    rows = ids[s:s + B]
                    n = len(rows)
                    if n < B:
                        rows = np.vstack([rows] + [rows[:1]] * (B - n))
                    mb = {"raw_embedding_batch": rows, "voxel_tensor_batch": zeros,
                          "caption_label_batch": np.arange(B), "category_list": list(cats_all[s:s + B]) +
                          [cats_all[s]] * (B - n), "model_list": list(mids_all[s:s + B]), "test_queue": True}
                    out.append(net.forward_pass(sess, mb)["text_encoder"]["encoder_output"][:n])
                return np.concatenate(out).astype(np.float32)

            cap_mids = [uids[i].split("_", 1)[1] for i in inp["cap_shape"]]
            T = embed_texts(cap_ids, cap_mids, [cat_of[m] for m in cap_mids])
            check = None
            if args.check_pickle:
                tups = utils.open_pickle(args.check_pickle)["caption_embedding_tuples"][:args.check_n]
                ref = np.stack([np.asarray(t[3], np.float32) for t in tups])
                got = embed_texts(np.stack([np.asarray(t[0], np.int32) for t in tups]), [t[2] for t in tups],
                                  [t[1] for t in tups])
                cos = (ref * got).sum(1) / (np.linalg.norm(ref, axis=1) * np.linalg.norm(got, axis=1))
                check = {"file": os.path.basename(args.check_pickle), "n": len(tups), "cos_min": float(cos.min()),
                         "cos_mean": float(cos.mean()), "max_abs_diff": float(np.abs(ref - got).max())}
    S = np.concatenate(shp).astype(np.float32)
    assert S.shape[0] == len(uids) and T.shape[0] == len(cap_ids)
    np.save(os.path.join(args.out_dir, "shapes.npy"), S)
    np.save(os.path.join(args.out_dir, "texts.npy"), T)
    meta = {"ckpt": os.path.basename(args.ckpt), "n_shapes": int(S.shape[0]), "n_captions": int(T.shape[0]),
            "dim": int(S.shape[1]), "tf_version": tf.__version__, "batch_size": B, "released_embedding_check": check}
    with open(os.path.join(args.out_dir, "embed_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    sys.exit(main())
