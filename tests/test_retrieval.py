"""1M-gallery retrieval code on tiny random data: exact search, hub offsets, ranks, metrics, result files, ANN."""
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from daer.retrieval.ann import mips_to_l2
from daer.retrieval.benchmark import ground_truth, load_embeddings, load_rankings, save_rankings, write_row
from daer.retrieval.search import hub_offsets, recall_at, target_rank, topk_inner

ROOT = Path(__file__).resolve().parent.parent


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run(name, argv, monkeypatch):
    monkeypatch.setattr(sys, "argv", [f"{name}.py", *argv])
    assert _script(name).main() == 0


def test_topk_inner_matches_dense_with_chunks_offset_and_exclude():
    g = torch.Generator().manual_seed(0)
    Q, G = torch.randn(37, 16, generator=g), torch.randn(301, 16, generator=g)
    off = torch.randn(301, generator=g)
    ex = torch.randint(-1, 301, (37,), generator=g)
    s, i = topk_inner(Q, G, 7, offset=off, q_chunk=10, g_chunk=64, exclude=ex)
    dense = Q @ G.T + off[None]
    m = ex >= 0
    dense[m.nonzero().squeeze(1), ex[m]] = float("-inf")
    ds, di = dense.topk(7, dim=1)
    assert torch.equal(i, di) and torch.allclose(s, ds)


def test_hub_offsets_are_chunked_log_sum_exp():
    g = torch.Generator().manual_seed(1)
    G, B = torch.randn(50, 8, generator=g), torch.randn(123, 8, generator=g)
    h = hub_offsets(G, B, beta=3.0, g_chunk=16, b_chunk=40)
    assert h.dtype == np.float32 and h.shape == (50,)
    assert np.allclose(h, (torch.logsumexp(3 * (G @ B.T), 1) / 3).numpy(), atol=1e-4)


def test_target_rank_inside_and_beyond_the_list():
    g = torch.Generator().manual_seed(2)
    Q, G = torch.randn(20, 8, generator=g), torch.randn(400, 8, generator=g)
    off = 0.3 * torch.randn(400, generator=g)
    gt = np.random.default_rng(0).integers(0, 400, 20)
    for o in (None, off):
        _, i = topk_inner(Q, G, 10, offset=o)
        ranked = i.numpy()
        s = Q @ G.T + (0 if o is None else o[None])
        ref = (s > s[torch.arange(20), torch.from_numpy(gt)][:, None]).sum(1).numpy() + 1
        assert np.array_equal(target_rank(Q, G, gt, ranked, o, chunk=64), ref)
        assert recall_at(ranked, gt) == {f"R@{k}": float((ref <= k).mean() * 100) for k in (1, 5, 10)}


def _emb_dir(tmp, n=300, nq=40, d=16, seed=0):
    """Gallery with nq query objects at random rows; each query = its object's embedding + noise."""
    rng = np.random.default_rng(seed)
    G = rng.normal(size=(n, d)).astype(np.float32)
    rows = rng.permutation(n)[:nq]
    glab = np.full(n, -1, np.int32)
    glab[rows] = np.arange(nq)
    Q = G[rows] + 0.8 * rng.normal(size=(nq, d)).astype(np.float32)
    unit = lambda x: (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float16)  # noqa: E731
    tmp.mkdir(parents=True, exist_ok=True)
    np.save(tmp / "gallery.points.npy", unit(G))
    np.save(tmp / "gallery.labels.npy", glab)
    np.save(tmp / "query.texts.npy", unit(Q))
    np.save(tmp / "query.labels.npy", np.arange(nq, dtype=np.int32))
    return rows


def test_embeddings_ground_truth_and_result_files(tmp_path):
    rows = _emb_dir(tmp_path / "emb")
    E = load_embeddings(str(tmp_path / "emb"))
    assert np.array_equal(E.gt, rows) and E.G.dtype == np.float32
    assert np.allclose(np.linalg.norm(E.G, axis=1), 1, atol=1e-6)
    with pytest.raises(AssertionError):
        ground_truth(np.array([0, -1, 1]), np.array([0, 1, 2]))
    ranked = np.arange(40 * 12).reshape(40, 12)
    p = save_rankings(str(tmp_path / "out"), "x", ranked, E.gt, np.arange(40) + 1)
    z = load_rankings(str(p))
    assert z["top10"].dtype == np.int32 and np.array_equal(z["top10"], ranked[:, :10])
    assert np.array_equal(z["gt"], E.gt) and np.array_equal(z["rank"], np.arange(40) + 1)
    write_row(str(tmp_path / "out"), "a", {"R@1": 1.0}, 300, 40)
    res = write_row(str(tmp_path / "out"), "b", {"R@1": 2.0}, 300, 40)
    assert res == json.loads((tmp_path / "out" / "retrieval_1m.json").read_text())
    assert res["rows"] == {"a": {"R@1": 1.0}, "b": {"R@1": 2.0}} and res["n_gallery"] == 300
    with pytest.raises(AssertionError):
        write_row(str(tmp_path / "out"), "c", {}, 301, 40)


def test_knn_and_hub_rows_end_to_end(tmp_path, monkeypatch):
    emb, out = tmp_path / "emb", tmp_path / "res"
    _emb_dir(emb)
    bank = np.random.default_rng(5).normal(size=(64, 16)).astype(np.float32)
    np.save(tmp_path / "bank.texts.npy", (bank / np.linalg.norm(bank, axis=1, keepdims=True)).astype(np.float16))
    _run("hub_offsets", ["--emb-dir", str(emb), "--bank", str(tmp_path / "bank.texts.npy")], monkeypatch)
    h = np.load(emb / "gallery.hub_lse56.npy")
    G = np.load(emb / "gallery.points.npy").astype(np.float32)
    B = np.load(tmp_path / "bank.texts.npy").astype(np.float32)
    assert np.allclose(h, (torch.logsumexp(56 * torch.from_numpy(G @ B.T), 1) / 56).numpy(), atol=1e-4)
    _run("retrieval_1m", ["knn", "--emb-dir", str(emb), "--out-dir", str(out), "--k", "20"], monkeypatch)
    _run("retrieval_1m", ["knn", "--emb-dir", str(emb), "--hub-coef", "0.8", "--out-dir", str(out), "--k", "20"],
         monkeypatch)
    res = json.loads((out / "retrieval_1m.json").read_text())
    assert set(res["rows"]) == {"knn", "hub"} and (res["n_gallery"], res["n_queries"]) == (300, 40)
    E = load_embeddings(str(emb))
    for row, off in (("knn", 0.0), ("hub", -0.8 * h)):
        s = E.Q @ E.G.T + off
        ref = (s > s[np.arange(40), E.gt][:, None]).sum(1) + 1
        z = load_rankings(str(out / f"rankings_{row}.npz"))
        assert np.array_equal(z["rank"], ref) and np.array_equal(z["top10"], np.argsort(-s, 1)[:, :10])
        for k in (1, 5, 10):
            assert res["rows"][row][f"R@{k}"] == pytest.approx((ref <= k).mean() * 100)


def test_gallery_and_pool_splits_from_the_training_corpus(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from build_splits import write_index

    from daer.data.packed import PackedPointText

    root = tmp_path / "corpus"
    (root / "shards").mkdir(parents=True)
    names = ["a_000", "b_000"]
    ids = {"a_000": [f"a{i}" for i in range(6)], "b_000": [f"b{i}" for i in range(4)]}
    for nm in names:
        (root / "shards" / f"{nm}.ids.txt").write_text("".join(f"{u}\n" for u in ids[nm]))
    np.save(root / "shards" / "a_000.valid.npy", np.array([1, 1, 1, 0, 1, 1], bool))
    # train: objects a0 (2 captions), a1, a2, b0, b1; queries: a4, b2 (held out of train)
    write_index(root, "train", names, [(0, 1, -1, "a1 x"), (0, 0, -1, "a0 first"), (1, 1, -1, "b1 x"),
                                       (0, 2, -1, "a2 x"), (0, 0, -1, "a0 second"), (1, 0, -1, "b0 x")])
    write_index(root, "retrieval_1m_query", names, [(0, 4, 0, "query a4"), (1, 2, 1, "query b2")])
    (tmp_path / "gallery_ids.txt").write_text("b2\na2\na4\nb1\n")
    _run("build_retrieval_1m_splits", ["--root", str(root), "--split-dir", str(tmp_path)], monkeypatch)
    gal = PackedPointText(root, "retrieval_1m_gallery")
    assert list(zip(gal.shard, gal.row, gal.label)) == [(1, 2, 1), (0, 2, -1), (0, 4, 0), (1, 1, -1)]
    pool = PackedPointText(root, "ers_pool")
    assert [pool.caption(i) for i in range(len(pool))] == ["a1 x", "a0 first", "b0 x"]
    assert list(zip(pool.shard, pool.row)) == [(0, 1), (0, 0), (1, 0)] and (pool.label == -1).all()
    (tmp_path / "gallery_ids.txt").write_text("b2\na4\na3\n")      # a3 has no valid point cloud
    with pytest.raises(SystemExit, match="no valid point cloud"):
        _run("build_retrieval_1m_splits", ["--root", str(root), "--split-dir", str(tmp_path)], monkeypatch)


def test_gallery_and_query_splits_from_files(corpus, tmp_path, monkeypatch):
    """Benchmark files over a packed root that holds only point shards (no training splits)."""
    from daer.data.packed import PackedPointText

    root = tmp_path / "gallery"
    shutil.copytree(corpus / "shards", root / "shards")
    shards = sorted(p.name[: -len(".ids.txt")] for p in (root / "shards").glob("*.ids.txt"))
    every = [u for s in shards for u in (root / "shards" / f"{s}.ids.txt").read_text().split()]
    gal = list(np.random.default_rng(0).permutation(every)[:12])
    qids, caps = [gal[7], gal[2], gal[10]], ["a red chair, tall", "Größe: 2 m", "lamp"]
    files = tmp_path / "retrieval_1m"
    files.mkdir()
    (files / "gallery_ids.txt").write_text("".join(f"{u}\n" for u in gal))
    (files / "query_ids.txt").write_text("".join(f"{u}\n" for u in qids))
    (files / "query_captions.txt").write_text("".join(f"{c}\n" for c in caps), encoding="utf-8")
    args = ["--from-files", "--root", str(root), "--split-dir", str(files)]
    _run("build_retrieval_1m_splits", args, monkeypatch)
    g, q = PackedPointText(root, "retrieval_1m_gallery"), PackedPointText(root, "retrieval_1m_query")
    ids = {s: (root / "shards" / f"{s}.ids.txt").read_text().split() for s in shards}
    assert [ids[g.shard_names[s]][r] for s, r in zip(g.shard, g.row)] == gal
    assert [ids[q.shard_names[s]][r] for s, r in zip(q.shard, q.row)] == qids
    assert [q.caption(i) for i in range(len(q))] == caps and np.array_equal(q.label, np.arange(3))
    assert np.array_equal(ground_truth(g.label, q.label), [7, 2, 10]) and (g.label >= 0).sum() == 3
    assert np.array_equal(q.points(1), g.points(2))
    assert not (root / "ers_pool.npz").exists()
    (files / "query_captions.txt").write_text("one caption\n")
    with pytest.raises(SystemExit, match="3 query ids but 1 captions"):
        _run("build_retrieval_1m_splits", args, monkeypatch)
    (files / "query_captions.txt").write_text("".join(f"{c}\n" for c in caps), encoding="utf-8")
    (files / "query_ids.txt").write_text("".join(f"{u}\n" for u in [gal[0], "unknown", gal[1]]))
    with pytest.raises(SystemExit, match="not in gallery_ids.txt"):
        _run("build_retrieval_1m_splits", args, monkeypatch)
    (files / "query_ids.txt").write_text("".join(f"{u}\n" for u in qids))
    (files / "gallery_ids.txt").write_text("".join(f"{u}\n" for u in gal + ["unknown"]))
    with pytest.raises(SystemExit, match="1 of 13 gallery ids have no valid point cloud"):
        _run("build_retrieval_1m_splits", args, monkeypatch)


def test_mips_to_l2_preserves_the_inner_product_order():
    rng = np.random.default_rng(3)
    G = rng.normal(size=(200, 8)).astype(np.float32)
    G /= np.linalg.norm(G, axis=1, keepdims=True)
    Q = rng.normal(size=(10, 8)).astype(np.float32)
    for off in (None, 0.2 * rng.normal(size=200).astype(np.float32)):
        Ga, Qa = mips_to_l2(G, Q, off)
        assert Ga.shape == (200, 10) and Qa.shape == (10, 10)
        d2 = ((Qa[:, None] - Ga[None]) ** 2).sum(-1)
        ip = Q @ G.T + (0 if off is None else off[None])
        assert np.allclose(d2, (Q ** 2).sum(1)[:, None] + 1 + (Ga[:, -1] ** 2 + (Ga[:, :-1] ** 2).sum(1)).max()
                           - 2 * ip, atol=1e-4)
        assert np.array_equal(np.argsort(d2, 1)[:, :5], np.argsort(-ip, 1)[:, :5])


def test_faiss_indices_return_the_exact_neighbours_on_tiny_data():
    pytest.importorskip("faiss")
    from daer.retrieval.ann import faiss_hnsw, faiss_ivf

    rng = np.random.default_rng(4)
    G = rng.normal(size=(500, 16)).astype(np.float32)
    G /= np.linalg.norm(G, axis=1, keepdims=True)
    Q = G[:20] + 0.05 * rng.normal(size=(20, 16)).astype(np.float32)
    Ga, Qa = mips_to_l2(G, Q)
    exact = np.argsort(-(Q @ G.T), 1)[:, :5]
    idx, _, _, params = faiss_ivf(Ga, Qa, 5, nlist=4, nprobe=4, threads=1)
    assert np.array_equal(idx, exact) and params == {"nlist": 4, "nprobe": 4}
    idx, _, _, params = faiss_hnsw(Ga, Qa, 5, threads=1)
    assert (idx[:, 0] == exact[:, 0]).all() and params["efSearch"] == 256
