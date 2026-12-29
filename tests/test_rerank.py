"""ERS re-ranker: token store, model forward, ERS fusion, re-ranker files, training-data sampling."""
import importlib.util
from pathlib import Path

import numpy as np
import torch

from daer.retrieval.rerank import (CrossModalReranker, RerankConfig, TokenStore, load_reranker, rerank_scores,
                                   save_reranker)
from daer.retrieval.search import ers_ranking, recall_at

ROOT = Path(__file__).resolve().parent.parent
D_TEXT, D_POINT, P = 32, 24, 8


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _model(seed=0, **kw):
    torch.manual_seed(seed)
    cfg = RerankConfig(d_text=D_TEXT, d_point=D_POINT, d_model=16, n_layers=2, n_heads=2, max_text=12,
                       n_point_tok=P, dropout=0.0, **kw)
    m = CrossModalReranker(cfg).eval()
    for p in m.head.parameters():  # non-zero head so rr depends on the inputs
        torch.nn.init.normal_(p)
    return m


def _inputs(Qn=3, K=5, seed=1):
    g = torch.Generator().manual_seed(seed)
    t_tok, t_glob = torch.randn(Qn, 12, D_TEXT, generator=g), torch.randn(Qn, D_TEXT, generator=g)
    t_mask = torch.zeros(Qn, 12, dtype=torch.long)
    for q in range(Qn):
        t_mask[q, : 2 + 3 * q] = 1
    p_tok = torch.randn(Qn, K, P, 2 * D_POINT, generator=g)
    p_ctr, p_glob = torch.rand(Qn, K, P, 3, generator=g), torch.randn(Qn, K, D_POINT, generator=g)
    return t_tok, t_mask, t_glob, p_tok, p_ctr, p_glob, torch.rand(Qn, K, generator=g)


def test_token_store_rows_and_order(tmp_path):
    a = np.arange(10 * 2 * 3, dtype=np.float16).reshape(10, 2, 3)
    np.save(tmp_path / "c.tok.npy", a)
    np.save(tmp_path / "c.ctr.npy", -a)
    rows = np.array([7, 2, 5, 0])
    st = TokenStore(str(tmp_path / "c"), rows, fields=("tok", "ctr"))
    assert len(st) == 4
    got = st.gather(np.array([[3, 0], [2, 1]]))
    assert np.array_equal(got["tok"], a[[0, 7, 5, 2]]) and np.array_equal(got["ctr"], -a[[0, 7, 5, 2]])
    assert np.array_equal(TokenStore(str(tmp_path / "c"), fields=("tok",)).gather(np.array([9, 1]))["tok"], a[[9, 1]])


def test_reranker_fusion_equivariance_and_text_mask():
    m = _model(fuse_init=10.0)
    t_tok, t_mask, t_glob, p_tok, p_ctr, p_glob, s1 = _inputs()
    o = m(t_tok, t_mask, t_glob, p_tok, p_ctr, p_glob, s1)
    assert o["score"].shape == o["rr"].shape == (3, 5)
    assert torch.allclose(o["score"], o["rr"] + 10.0 * s1, atol=1e-5)
    # rr does not depend on the stage-1 score, candidates are scored independently
    assert torch.allclose(m(t_tok, t_mask, t_glob, p_tok, p_ctr, p_glob, torch.zeros_like(s1))["rr"], o["rr"])
    perm = torch.randperm(5)
    o2 = m(t_tok, t_mask, t_glob, p_tok[:, perm], p_ctr[:, perm], p_glob[:, perm], s1[:, perm])
    assert torch.allclose(o2["rr"], o["rr"][:, perm], atol=1e-4)
    t_tok2 = t_tok.clone()
    t_tok2[0, 2:] = 99.0                             # caption tokens outside the mask are ignored
    assert torch.allclose(m(t_tok2, t_mask, t_glob, p_tok, p_ctr, p_glob, s1)["rr"], o["rr"], atol=1e-4)
    p_tok2 = p_tok.clone()
    p_tok2[..., D_POINT:] = 0.0                      # the second token level enters the score
    assert not torch.allclose(m(t_tok, t_mask, t_glob, p_tok2, p_ctr, p_glob, s1)["rr"], o["rr"])
    loss = torch.nn.functional.cross_entropy(m.train()(t_tok, t_mask, t_glob, p_tok, p_ctr, p_glob, s1)["score"],
                                             torch.zeros(3, dtype=torch.long))
    loss.backward()
    assert m.fuse.grad is not None and m.t_in[1].weight.grad is not None and m.p_in[1][1].weight.grad is not None


def test_ers_ranking_formula_and_stage1_tail():
    idx = np.array([[10, 11, 12, 13, 14]])
    s1 = np.array([[0.5, 0.4, 0.3, 0.2, 0.1]], np.float32)
    cos = s1 + np.array([[0.0, 0.3, 0.0, 0.0, 0.0]], np.float32)   # object 11 has a hub term c h = 0.3
    rr = np.array([[0.0, 9.0, 5.0, 9.0, 9.0]], np.float32)
    out = ers_ranking(idx, rr, s1, cos, K=3, w=1.0, lam=10.0)
    # fused: 10: 0.5, 11: 9 - 3 + 0.4 = 6.4, 12: 5.3; ranks 4-5 keep stage-1 order
    assert out.tolist() == [[11, 12, 10, 13, 14]]
    assert ers_ranking(idx, rr, s1, cos, K=5, w=1e6, lam=0.0).tolist() == idx.tolist()
    rng = np.random.default_rng(0)
    rr, s1 = rng.normal(size=(4, 20)).astype(np.float32), np.sort(rng.random((4, 20)), 1)[:, ::-1].astype(np.float32)
    cos = s1 + rng.random((4, 20)).astype(np.float32)
    idx = rng.permutation(1000)[:80].reshape(4, 20)
    ref = np.take_along_axis(idx, np.argsort(-((rr + 100 * s1) - 10 * (cos - s1)), 1, kind="stable"), 1)
    assert np.array_equal(ers_ranking(idx, rr, s1, cos), ref)
    assert recall_at(ref, ref[:, 0], (1, 5)) == {"R@1": 100.0, "R@5": 100.0}


class _TinyText(torch.nn.Module):
    """Deterministic text encoder with the interface of OpenCLIPTextEncoder (tokenize, forward)."""

    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(50, D_TEXT)

    def tokenize(self, texts):
        ids = torch.zeros(len(texts), 12, dtype=torch.long)
        for i, t in enumerate(texts):
            w = [1 + (hash(x) % 49) for x in t.split()][:12]
            ids[i, : len(w)] = torch.tensor(w)
        return ids

    def forward(self, ids):
        tok = self.emb(ids)
        mask = (ids > 0).long()
        return {"tokens": tok, "mask": mask, "global": torch.nn.functional.normalize(tok.sum(1), dim=-1)}


def test_rerank_scores_batching_and_file_round_trip(tmp_path):
    m = _model(seed=3)
    rng = np.random.default_rng(0)
    n = 30
    np.save(tmp_path / "g.tok.npy", rng.normal(size=(n, P, D_POINT)).astype(np.float16))
    np.save(tmp_path / "g.tokm.npy", rng.normal(size=(n, P, D_POINT)).astype(np.float16))
    np.save(tmp_path / "g.ctr.npy", rng.random((n, P, 3)).astype(np.float16))
    np.save(tmp_path / "g.gu.npy", rng.normal(size=(n, D_POINT)).astype(np.float16))
    store = TokenStore(str(tmp_path / "g"))
    enc = _TinyText().eval()
    caps = ["a red chair", "small wooden table with four legs", "lamp", "a blue car", "green tree in a pot"]
    cand = rng.integers(0, n, (5, 6))
    s1 = rng.random((5, 6)).astype(np.float32)
    dev = torch.device("cpu")
    rr2 = rerank_scores(m, enc, store, caps, cand, s1, dev, q_batch=2)
    rr5 = rerank_scores(m, enc, store, caps, cand, s1, dev, q_batch=5)
    assert rr2.shape == (5, 6) and np.allclose(rr2, rr5, atol=1e-4)
    path = tmp_path / "rr" / "last.pt"
    save_reranker(m, str(path), {"step": 7})
    m2 = load_reranker(str(path))
    assert m2.cfg == m.cfg and torch.load(path, weights_only=False)["extra"] == {"step": 7}
    assert np.allclose(rerank_scores(m2, enc, store, caps, cand, s1, dev), rr5, atol=1e-5)
    ck = torch.load(path, weights_only=False)
    ck["cfg"] = {**ck["cfg"], "coarse_tok": 0, "use_globals": True, "use_tokens": True}   # other keys are not read
    torch.save(ck, path)
    assert load_reranker(str(path)).cfg == m.cfg


def test_training_candidates_follow_the_strata(tmp_path):
    tr = _script("train_reranker")
    strata = tr.parse_strata("1-10:8,11-50:10,51-200:8,201-1000:4,rand:1")
    assert strata == ([(0, 10, 8), (10, 50, 10), (50, 200, 8), (200, 1000, 4)], 1)
    n = 1500
    np.save(tmp_path / "p.tok.npy", np.zeros((n, 1, 1), np.float16))
    store = TokenStore(str(tmp_path / "p"), fields=("tok",))
    rng = np.random.default_rng(0)
    shortlist = np.stack([rng.permutation(np.delete(np.arange(n), i))[:1000] for i in range(5)]).astype(np.int32)
    ds = tr.PoolQueries(np.arange(5), shortlist, store, [f"c{i}" for i in range(5)], strata, seed=0)
    cap, idx, g = ds[3]
    assert cap == "c3" and idx[0] == 3 and len(idx) == 32 and g["tok"].shape == (32, 1, 1)
    row = shortlist[3]
    for (lo, hi), part in zip([(0, 10), (10, 50), (50, 200), (200, 1000)], np.split(idx[1:31], [8, 18, 26])):
        assert np.isin(part, row[lo:hi]).all() and len(np.unique(part)) == len(part)
    assert idx[31] != 3
    assert np.array_equal(ds[3][1], idx)             # deterministic per (seed, epoch, item)
    ds.epoch = 1
    assert not np.array_equal(ds[3][1], idx)
