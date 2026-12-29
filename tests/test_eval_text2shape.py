"""Text2Shape evaluation: metrics / rankings on toy similarities, point-cloud reader, data preparation scripts and
scripts/eval_text2shape.py end to end (from cached embeddings and with the small model)."""
import csv
import json
import math
import pickle
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import prepare_p2w_clouds  # noqa: E402
from daer.data.packed import pc_norm  # noqa: E402
from daer.eval.text2shape import NpzClouds, pr_at_k, rankings, retrieval_metrics, split_protocol  # noqa: E402


GALLERY = ["03001627_c1", "04379243_t1", "03001627_c2", "03001627_c3", "04379243_t3", "03001627_c4"]


def test_pr_at_k_hand_checked():
    # text -> shape: one relevant shape per caption
    g_lab = np.arange(6)
    q_lab = np.array([0, 2, 5])
    sim = torch.tensor([[0.9, 0.5, 0.4, 0.3, 0.2, 0.1],     # shape 0 at rank 1
                        [0.9, 0.8, 0.7, 0.1, 0.2, 0.3],     # shape 2 at rank 3
                        [0.6, 0.5, 0.4, 0.3, 0.2, 0.1]])    # shape 5 at rank 6
    r = pr_at_k(sim, q_lab, g_lab)
    assert math.isclose(r["RR@1"], 100 / 3)
    assert math.isclose(r["RR@5"], 200 / 3)
    assert math.isclose(r["NDCG@5"], (1 + 1 / math.log2(4) + 0) / 3 * 100)
    assert math.isclose(r["MRR"], (1 + 1 / 3 + 1 / 6) / 3 * 100)
    # shape -> text: three relevant captions, ranked 2, 3 and 5
    g_lab = np.array([0, 0, 1, 1, 1, 2])
    sim = torch.tensor([[0.9, 0.1, 0.8, 0.7, 0.2, 0.3]])
    r = pr_at_k(sim, np.array([1]), g_lab)
    dcg = 1 / math.log2(3) + 1 / math.log2(4) + 1 / math.log2(6)
    idcg = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert r["RR@1"] == 0 and r["RR@5"] == 100
    assert math.isclose(r["NDCG@5"], dcg / idcg * 100)
    assert math.isclose(r["MRR"], 50.0)


def test_retrieval_metrics_and_rankings():
    S = torch.eye(6) * 3.0                     # scale is removed by the L2 normalisation
    T = torch.tensor([[0.9, 0.5, 0.4, 0.3, 0.2, 0.1],
                      [0.9, 0.8, 0.7, 0.1, 0.2, 0.3],
                      [0.6, 0.5, 0.4, 0.3, 0.2, 0.1],
                      [0.1, 0.2, 0.3, 0.4, 0.5, 0.9],
                      [0.1, 0.9, 0.3, 0.4, 0.5, 0.2],
                      [0.1, 0.2, 0.3, 0.9, 0.5, 0.4],
                      [0.1, 0.2, 0.3, 0.4, 0.9, 0.5]])
    t_shape = np.array([0, 2, 5, 5, 1, 3, 4])
    r = retrieval_metrics(S, T, t_shape)
    assert r["n_shapes"] == 6 and r["n_captions"] == 7
    assert math.isclose(r["T2S"]["RR@1"], 5 / 7 * 100)               # all but captions 1 and 2 hit at rank 1
    assert math.isclose(r["T2S"]["NDCG@5"], (5 + 0.5) / 7 * 100)      # caption 1 at rank 3, caption 2 at rank 6
    Tn = F.normalize(T, dim=-1)
    assert r["S2T"] == {k: float(v) for k, v in pr_at_k(Tn.T.contiguous(), np.arange(6), t_shape).items()}
    rk = rankings(S, T, k=10)
    assert rk["t2s"].shape == (7, 6) and rk["s2t"].shape == (6, 7)          # k capped at the gallery size
    assert (rk["t2s"] == np.argsort(-T.numpy(), axis=1)).all()
    s2t_sim = np.take_along_axis(Tn.T.numpy(), rk["s2t"].astype(np.int64), 1)        # ties among captions: any order
    assert (np.diff(s2t_sim, axis=1) <= 1e-7).all() and (rk["s2t"][:, 0] == Tn.T.numpy().argmax(1)).all()
    assert rk["t2s"].dtype == np.int32


def test_npz_clouds_subsampling(tmp_path):
    rng = np.random.default_rng(0)
    pts = rng.uniform(size=(2, 50, 6)).astype(np.float16)
    np.savez(tmp_path / "c.npz", uids=np.array(["03001627_a", "04379243_b"]), points=pts)
    full = NpzClouds(str(tmp_path / "c.npz"), n_points=50)
    assert full.has("04379243_b") and not full.has("03001627_b")
    p = pts[1].astype(np.float32)
    got = full.get("04379243_b", 7)                   # as many points as stored: used as stored
    assert got.dtype == np.float32 and got.shape == (50, 6)
    assert np.allclose(got[:, :3], pc_norm(p[:, :3])) and np.allclose(got[:, 3:], p[:, 3:])
    sub = NpzClouds(str(tmp_path / "c.npz"), n_points=20).get("04379243_b", 7)
    sel = np.random.default_rng(7).choice(50, 20, replace=False)   # seed = position of the shape in the gallery
    assert np.allclose(sub[:, :3], pc_norm(p[sel, :3])) and np.allclose(sub[:, 3:], p[sel, 3:])


def make_text2shape(root: Path, n_points: int = 64):
    """Small Text2Shape layout: shapenet/{shapenet.json, processed_captions_{val,test}.p}, captions CSV and the
    Parts2Words release (directory + zip) with clouds of every test shape but t2."""
    t2s = root / "shapenet"
    t2s.mkdir(parents=True)
    words = ["<pad>", "a", "red", "chair", "table", "wooden", "tall"]
    (t2s / "shapenet.json").write_text(json.dumps({"idx_to_word": {str(i): w for i, w in enumerate(words)}}))
    splits = {"test": [("Chair", "c1"), ("Table", "t1"), ("Chair", "c1"), ("Chair", "c2"), ("Table", "t2"),
                       ("Chair", "c3"), ("Table", "t3"), ("Chair", "c4")],
              "val": [("Table", "t9"), ("Chair", "c9")]}
    for split, rows in splits.items():
        tuples = [(np.array([1, 2, 3, 0, 0]), cat, f"{mid}.nrrd") for cat, mid in rows]
        with open(t2s / f"processed_captions_{split}.p", "wb") as fh:
            pickle.dump({"caption_tuples": tuples}, fh)
    with open(root / "captions.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "modelId", "description", "category"])
        for i, (mid, text) in enumerate([("c1", "a red  chair"), ("t1", "a wooden table"), ("c1", ""),
                                         ("c2", "a tall\nchair"), ("t2", "a table"), ("c1", "red chair"),
                                         ("c3", "a chair"), ("t3", "a round table"), ("c4", "a small chair")]):
            w.writerow([i, mid, text, "x"])
    rng = np.random.default_rng(1)
    clouds = {m: [rng.uniform(size=(n_points, 6)).astype(np.float32), "parts"]
              for m in ("c1", "t1", "c2", "c3", "t3", "c4", "c9")}
    p2w = root / "parts2words"
    p2w.mkdir()
    with open(p2w / prepare_p2w_clouds.PKL, "wb") as fh:
        pickle.dump(clouds, fh)
    with zipfile.ZipFile(root / "p2w_data.zip", "w") as z:
        z.write(p2w / prepare_p2w_clouds.PKL, prepare_p2w_clouds.PKL)
    return t2s, clouds


def run(script: str, *args):
    subprocess.run([sys.executable, str(ROOT / "scripts" / script), *map(str, args)], check=True)


def test_prepare_scripts(tmp_path):
    t2s, clouds = make_text2shape(tmp_path)
    run("prepare_text2shape.py", "--t2s-dir", t2s, "--out-dir", tmp_path / "corpus")
    assert (tmp_path / "corpus" / "t2s_test_ids.txt").read_text().split() == [
        "03001627_c1", "03001627_c2", "03001627_c3", "03001627_c4", "04379243_t1", "04379243_t2", "04379243_t3"]
    assert (tmp_path / "corpus" / "t2s_val_ids.txt").read_text().split() == ["03001627_c9", "04379243_t9"]

    keep, pts = prepare_p2w_clouds.collect(clouds, ["03001627_c2", "04379243_t2", "03001627_c1"])
    assert keep == ["03001627_c2", "03001627_c1"] and pts.dtype == np.float16
    assert np.array_equal(pts[1], clouds["c1"][0].astype(np.float16))          # stored points, stored axes
    for src in (tmp_path / "parts2words", tmp_path / "p2w_data.zip"):
        run("prepare_p2w_clouds.py", "--p2w", src, "--t2s-dir", t2s, "--out", tmp_path / "p2w.test.npz")
        d = np.load(tmp_path / "p2w.test.npz")
        assert list(d["uids"]) == GALLERY                                          # first-appearance order
        assert d["points"].shape == (6, 64, 6) and d["points"].dtype == np.float16
        assert np.array_equal(d["points"][2], clouds["c2"][0].astype(np.float16))
    uids, caps = split_protocol(str(t2s), str(tmp_path / "captions.csv"),
                                NpzClouds(str(tmp_path / "p2w.test.npz"), 64))
    assert uids == GALLERY
    assert caps == [(0, "a red chair"), (0, "red chair"), (1, "a wooden table"), (2, "a tall chair"),
                    (3, "a chair"), (4, "a round table"), (5, "a small chair")]


def test_eval_text2shape_from_embeddings(tmp_path):
    t2s, _ = make_text2shape(tmp_path)
    run("prepare_p2w_clouds.py", "--p2w", tmp_path / "parts2words", "--t2s-dir", t2s, "--out", tmp_path / "p2w.npz")
    emb = tmp_path / "emb"
    emb.mkdir()
    S = np.eye(6, 8, dtype=np.float16)
    T = np.stack([S[0] + 0.1 * S[2], S[2], S[1], S[2] + 0.1 * S[0], S[3], S[4], S[5]]).astype(np.float16)
    np.save(emb / "shapes.npy", S)
    np.save(emb / "texts.npy", T)
    out = tmp_path / "out"
    run("eval_text2shape.py", "--t2s-dir", t2s, "--csv", tmp_path / "captions.csv", "--clouds", tmp_path / "p2w.npz",
        "--out-dir", out, "--emb-dir", emb)                    # no --config: no model is loaded
    res = json.loads((out / "text2shape.json").read_text())
    assert res["config"] is None and res["n_shapes"] == 6 and res["n_captions"] == 7
    assert math.isclose(res["T2S"]["RR@1"], 6 / 7 * 100)        # caption 1 ("red chair") retrieves shape 2 first
    rk = np.load(out / "rankings.npz")
    assert rk["t2s"].shape == (7, 6) and rk["s2t"].shape == (6, 7)
    assert rk["caption_shape"].tolist() == [0, 0, 1, 2, 3, 4, 5]
    assert rk["t2s"][:, 0].tolist() == [0, 2, 1, 2, 3, 4, 5]
    assert (out / "shape_ids.txt").read_text().split() == GALLERY


def test_eval_text2shape_with_model(tmp_path, small_config):
    t2s, _ = make_text2shape(tmp_path, n_points=300)
    run("prepare_p2w_clouds.py", "--p2w", tmp_path / "parts2words", "--t2s-dir", t2s, "--out", tmp_path / "p2w.npz")
    cfg = tmp_path / "small.yaml"
    cfg.write_text(yaml.safe_dump(small_config(dap={})))            # DAP model: the 3D embedding is the DAP pooling
    common = ["--t2s-dir", t2s, "--csv", tmp_path / "captions.csv", "--clouds", tmp_path / "p2w.npz",
              "--n-points", 256, "--emb-dir", tmp_path / "emb"]
    run("eval_text2shape.py", "--config", cfg, "--out-dir", tmp_path / "a", *common)
    S, T = np.load(tmp_path / "emb" / "shapes.npy"), np.load(tmp_path / "emb" / "texts.npy")
    assert S.shape == (6, 64) and T.shape == (7, 64) and S.dtype == T.dtype == np.float16
    assert np.allclose(np.linalg.norm(S.astype(np.float32), axis=1), 1, atol=1e-2)
    run("eval_text2shape.py", "--out-dir", tmp_path / "b", *common)          # cached embeddings, no model
    a, b = (json.loads((tmp_path / d / "text2shape.json").read_text()) for d in ("a", "b"))
    assert a["config"] == str(cfg) and b["config"] is None
    assert a["n_shapes"] == b["n_shapes"] == 6 and a["n_captions"] == b["n_captions"] == 7
    for d in ("T2S", "S2T"):     # fp32 embeddings vs their float16 copies: same metrics up to rank ties
        assert set(a[d]) == {"RR@1", "RR@5", "NDCG@5", "MRR"}
        assert all(abs(a[d][k] - b[d][k]) <= 100 / 6 for k in a[d])
