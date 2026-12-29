#!/usr/bin/env python
"""Text-to-3D retrieval on the 1M-object gallery: 5,000 captions as queries, the query's own object as the
only relevant item, R@1 / R@5 / R@10 (%). Inputs: a model's embedding directory (``scripts/embed_retrieval_1m.py``;
layout in :mod:`daer.retrieval.benchmark`). Every mode adds a row to ``<out-dir>/retrieval_1m.json`` and writes
``<out-dir>/rankings_<row>.npz``.

    # exact cosine KNN (row knn), fp32
    python scripts/retrieval_1m.py knn --emb-dir EMB --out-dir OUT/retrieval_1m
    # exact search on s1 = cos - 0.8 h(o) (row hub; h from scripts/hub_offsets.py)
    python scripts/retrieval_1m.py knn --emb-dir EMB --hub-coef 0.8 --out-dir OUT/retrieval_1m
    # ANN indices on the cosine, top 200, 32 threads (rows ivf, hnsw, diskann)
    python scripts/retrieval_1m.py ann --emb-dir EMB --methods ivf hnsw diskann --out-dir OUT/retrieval_1m
    # ERS (row ers): top-200 shortlist by s1, re-ranked by rr - 10 (cos - s1) + 100 s1
    python scripts/retrieval_1m.py ers --emb-dir EMB --cache work/retrieval_1m/cache/retrieval_1m_gallery \
        --reranker checkpoints/ers_reranker.pt --out-dir OUT/retrieval_1m

ERS: stage 1 is the exact top-K (K = 200) of s1 = cos - c h(o) (c = 0.8, h = log-sum-exp scale 56 over the
``ers_pool`` caption bank); stage 2 scores the K candidates with the cross-modal re-ranker (the query caption's token
states x the candidates' cached Uni3D-g point tokens) and orders them by rr - lam (cos - s1) + w s1 (lam = 10,
w = 100); objects below the shortlist keep their stage-1 order.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from daer.paths import env_dir
from daer.retrieval.benchmark import QUERY_SPLIT, captions, hub_path, load_embeddings, save_rankings, write_row
from daer.retrieval.search import ers_ranking, recall_at, target_rank, topk_inner

KS = (1, 5, 10)


def _device() -> torch.device:
    torch.backends.cuda.matmul.allow_tf32 = False   # exact fp32 scores (TF32 rounding creates near-ties)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _hub(args, dev) -> torch.Tensor:
    return torch.from_numpy(np.load(args.hub or hub_path(args.emb_dir)).astype(np.float32)).to(dev)


def _finish(args, row: str, E, ranked: np.ndarray, rank: np.ndarray, settings: dict) -> None:
    r = {**recall_at(ranked, E.gt, KS), **settings}
    write_row(args.out_dir, row, r, len(E.G), len(E.Q))
    save_rankings(args.out_dir, row, ranked, E.gt, rank)
    print(f"[retrieval_1m] {row}: " + " ".join(f"{k} {r[k]:.2f}" for k in ("R@1", "R@5", "R@10")), flush=True)


def cmd_knn(args) -> None:
    dev = _device()
    E = load_embeddings(args.emb_dir)
    G, Q = torch.from_numpy(E.G).to(dev), torch.from_numpy(E.Q).to(dev)
    off = -args.hub_coef * _hub(args, dev) if args.hub_coef else None
    _sync()
    t0 = time.time()
    _, i = topk_inner(Q, G, args.k, offset=off)
    _sync()
    ms = (time.time() - t0) / len(Q) * 1000
    ranked = i.cpu().numpy()
    rank = target_rank(Q, G, E.gt, ranked, off)
    sim = "cosine" + (f" - {args.hub_coef:g} * h_lse56" if off is not None else "")
    _finish(args, args.row or ("hub" if off is not None else "knn"), E, ranked, rank,
            {"similarity": sim, "latency_ms": ms})


def cmd_ann(args) -> None:
    from daer.retrieval.ann import run_ann

    E = load_embeddings(args.emb_dir)
    for m in args.methods:
        idx, build, search, params = run_ann(m, E.G, E.Q, args.k, workdir=f"{args.workdir}/{m}_{os.getpid()}",
                                             threads=args.threads)
        hit = idx == E.gt[:, None]
        rank = np.where(hit.any(1), hit.argmax(1) + 1, 0)
        _finish(args, m, E, idx, rank, {"similarity": "cosine", "k": args.k, "params": params, "threads": args.threads,
                                        "build_s": build, "latency_ms": search / len(E.Q) * 1000})


def cmd_ers(args) -> None:
    from daer.models.clip_text import OpenCLIPTextEncoder
    from daer.retrieval.rerank import TokenStore, load_reranker, rerank_scores

    dev = _device()
    E = load_embeddings(args.emb_dir)
    caps = captions(args.root, QUERY_SPLIT)
    assert len(caps) == len(E.Q), "query embeddings and query split differ"
    store = TokenStore(args.cache)
    assert len(store) == len(E.G), (len(store), len(E.G))
    G, Q = torch.from_numpy(E.G).to(dev), torch.from_numpy(E.Q).to(dev)
    h = _hub(args, dev)
    _sync()
    t0 = time.time()
    s1, idx_t = topk_inner(Q, G, args.k, offset=-args.hub_coef * h)
    _sync()
    stage1_ms = (time.time() - t0) / len(Q) * 1000
    cos = (s1 + args.hub_coef * h[idx_t]).cpu().numpy().astype(np.float32)
    idx, s1 = idx_t.cpu().numpy(), s1.cpu().numpy()
    rank_s1 = target_rank(Q, G, E.gt, idx, -args.hub_coef * h)   # ERS keeps the stage-1 order below the shortlist
    del G, Q
    model = load_reranker(args.reranker, dev)
    enc = OpenCLIPTextEncoder(weights=args.weights).to(dev).eval()
    t0 = time.time()
    rr = rerank_scores(model, enc, store, caps, idx, s1, dev, q_batch=args.q_batch)
    rerank_ms = (time.time() - t0) / len(idx) * 1000
    ranked = ers_ranking(idx, rr, s1, cos, K=args.k, w=args.w, lam=args.lam)
    hit = ranked == E.gt[:, None]
    rank = np.where(hit.any(1), hit.argmax(1) + 1, rank_s1)
    _finish(args, args.row, E, ranked, rank,
            {"K": args.k, "w": args.w, "lam": args.lam, "hub": "lse56", "hub_coef": args.hub_coef,
             "reranker": Path(args.reranker).name, "stage1_latency_ms": stage1_ms, "rerank_ms_per_query": rerank_ms})


def main() -> int:
    work = env_dir("DAER_WORK")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    knn, ann, ers = sub.add_parser("knn"), sub.add_parser("ann"), sub.add_parser("ers")
    for p in (knn, ann, ers):
        p.add_argument("--emb-dir", required=True, help="model embedding directory")
        p.add_argument("--out-dir", required=True)
    for p in (knn, ers):
        p.add_argument("--hub", default=None, help="hub offsets (default <emb-dir>/gallery.hub_lse56.npy)")
    knn.add_argument("--hub-coef", type=float, default=0.0, help="> 0: rank by s1 = cos - c * h(o)")
    knn.add_argument("--k", type=int, default=200, help="list depth searched")
    knn.add_argument("--row", default=None, help="row name (default knn, or hub with --hub-coef)")
    ann.add_argument("--methods", nargs="+", default=["ivf", "hnsw", "diskann"])
    ann.add_argument("--k", type=int, default=200)
    ann.add_argument("--threads", type=int, default=32)
    ann.add_argument("--workdir", default=str(work / "ann"), help="DiskANN index files (deleted after the search)")
    ers.add_argument("--root", default=str(env_dir("DAER_DATA") / "corpus"),
                     help="packed root with the query captions")
    ers.add_argument("--cache", default=str(work / "retrieval_1m" / "cache" / "retrieval_1m_gallery"),
                     help="token cache prefix of the gallery (scripts/cache_tokens.py)")
    ers.add_argument("--reranker", default=str(ROOT / "checkpoints" / "ers_reranker.pt"))
    ers.add_argument("--weights", default=str(env_dir("DAER_MODELS") / "eva02_e14p" / "open_clip_model.safetensors"))
    ers.add_argument("--hub-coef", type=float, default=0.8)
    ers.add_argument("--k", type=int, default=200, help="shortlist size K")
    ers.add_argument("--w", type=float, default=100.0, help="weight of s1 in the fused score")
    ers.add_argument("--lam", type=float, default=10.0, help="weight of the hub term (cos - s1) in the fused score")
    ers.add_argument("--q-batch", type=int, default=16)
    ers.add_argument("--row", default="ers")
    args = ap.parse_args()
    {"knn": cmd_knn, "ann": cmd_ann, "ers": cmd_ers}[args.cmd](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
