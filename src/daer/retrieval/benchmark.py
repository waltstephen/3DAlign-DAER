"""Files of the 1M-object text-to-3D retrieval benchmark (``retrieval_1m``).

Packed splits (:class:`daer.data.packed.PackedPointText` format, ``scripts/build_retrieval_1m_splits.py``):
``retrieval_1m_gallery`` (1,000,000 Objaverse / Objaverse-XL objects; label = row of the object in the query split,
-1 for distractors), ``retrieval_1m_query`` (5,000 captions, one per query object; label = query row) and
``ers_pool`` (training objects outside the gallery, one caption each: hub caption bank and re-ranker training data).
The gallery and query splits are built either from the files ``$DAER_DATA/retrieval_1m/{gallery_ids, query_ids,
query_captions}.txt`` over packed gallery clouds (``--from-files``) or from the training corpus, which also gives
``ers_pool``.

Embedding directory of one model (``scripts/embed_retrieval_1m.py``, ``scripts/hub_offsets.py``)::

    gallery.points.npy      (N, d)   point embeddings, gallery row order
    gallery.labels.npy      (N,)     int32 gallery split labels
    query.texts.npy         (nq, d)  caption embeddings, query row order
    query.labels.npy        (nq,)    int32 query split labels
    gallery.hub_lse56.npy   (N,)     float32 hub offsets h(o)

Result directory (``scripts/retrieval_1m.py``)::

    retrieval_1m.json       {"n_gallery", "n_queries", "rows": {<row>: {"R@1", "R@5", "R@10", <settings>}}}
    rankings_<row>.npz      top10 (nq, 10) int32 gallery rows; gt (nq,) int64 gallery row of the query's object;
                            rank (nq,) int64 1-based rank of that object (0 = not returned by an ANN index)

Relevance is instance-level: the only relevant gallery object of a query is the object it was written for.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np

GALLERY_SPLIT = "retrieval_1m_gallery"
QUERY_SPLIT = "retrieval_1m_query"
POOL_SPLIT = "ers_pool"
RESULTS_JSON = "retrieval_1m.json"


@dataclass
class Embeddings:
    G: np.ndarray    # (ng, d) float32 L2-normalised gallery embeddings
    Q: np.ndarray    # (nq, d) float32 L2-normalised query embeddings
    gt: np.ndarray   # (nq,) int64 gallery row of each query's object


def _unit(x) -> np.ndarray:
    x = np.array(x, np.float32)  # copy: the input may be a read-only memmap
    x /= np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12)
    return x


def ground_truth(gallery_labels: np.ndarray, query_labels: np.ndarray) -> np.ndarray:
    """Gallery row of every query (the row whose label equals the query's label)."""
    pos = {int(l): i for i, l in enumerate(gallery_labels) if l >= 0}
    missing = [int(l) for l in query_labels if int(l) not in pos]
    assert not missing, f"{len(missing)} query objects are not in the gallery"
    return np.array([pos[int(l)] for l in query_labels], np.int64)


def load_embeddings(emb_dir: str) -> Embeddings:
    """Gallery / query embeddings of a model directory, re-normalised in fp32 (fp32 scoring keeps the rank decisions
    among the near-ties at the top of a 1M gallery exact), and the ground-truth rows."""
    e = Path(emb_dir)
    gt = ground_truth(np.load(e / "gallery.labels.npy"), np.load(e / "query.labels.npy"))
    return Embeddings(G=_unit(np.load(e / "gallery.points.npy", mmap_mode="r")),
                      Q=_unit(np.load(e / "query.texts.npy")), gt=gt)


def hub_path(emb_dir: str, beta: float = 56.0) -> Path:
    return Path(emb_dir) / f"gallery.hub_lse{beta:g}.npy"


def captions(root: str, split: str) -> List[str]:
    from daer.data.packed import PackedPointText

    ds = PackedPointText(root, split)
    return [ds.caption(i) for i in range(len(ds))]


def save_rankings(out_dir: str, row: str, ranked: np.ndarray, gt: np.ndarray, rank: np.ndarray) -> Path:
    p = Path(out_dir) / f"rankings_{row}.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, top10=np.asarray(ranked)[:, :10].astype(np.int32), gt=np.asarray(gt, np.int64),
                        rank=np.asarray(rank, np.int64))
    return p


def load_rankings(path: str) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in ("top10", "gt", "rank")}


def write_row(out_dir: str, row: str, result: dict, n_gallery: int, n_queries: int) -> dict:
    """Add or replace ``row`` in ``<out_dir>/retrieval_1m.json``; returns the whole file content."""
    p = Path(out_dir) / RESULTS_JSON
    p.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(p.read_text()) if p.exists() else {}
    for k, v in (("n_gallery", n_gallery), ("n_queries", n_queries)):
        assert res.get(k, v) == v, f"{p} holds rows of another protocol ({k} {res[k]} != {v})"
        res[k] = v
    res.setdefault("rows", {})[row] = result
    p.write_text(json.dumps(res, indent=1))
    return res
