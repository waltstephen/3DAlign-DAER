"""Text2Shape retrieval protocol (ShapeNet chairs + tables, test split).

* Shapes: the shapes of the official Text2Shape split file ``processed_captions_<split>.p`` in first-appearance order
  that have a Parts2Words coloured point cloud (``p2w.<split>.npz`` from ``scripts/prepare_p2w_clouds.py``: 10,000
  xyz + rgb points per shape, in the stored axes of the Parts2Words data release).
* Captions: all non-empty ``description`` rows of ``captions.tablechair.csv`` of these shapes (whitespace-normalised,
  CSV order), as released with Text2Shape (no tokenisation or spelling correction).
* Gallery: one joint chair + table gallery. Text-to-shape (T2S): caption -> shapes, one relevant shape;
  shape-to-text (S2T): shape -> captions, all captions of the shape relevant.
* Metrics (:func:`pr_at_k`, the definitions of TriCoLo ``compute_pr_at_k``): RR@k = share of queries with >= 1
  relevant item in the top k; NDCG@5 with binary relevance and ideal DCG from min(#relevant, 5); MRR over the full
  ranking; all in %.
"""
from __future__ import annotations

import csv
import json
import pickle
import re
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from daer.data.packed import pc_norm

SYNSET = {"chair": "03001627", "table": "04379243", "03001627": "03001627", "04379243": "04379243"}


def load_split(t2s_dir: str, split: str) -> Tuple[List[str], List[str], List[Tuple[int, str]]]:
    """Shape ids ``<synset>_<model_id>`` in first-appearance order, their synsets, and the processed token captions
    ``(shape index, text)`` (word ids up to the first pad, joined with spaces)."""
    vocab = json.load(open(Path(t2s_dir) / "shapenet.json"))["idx_to_word"]
    with open(Path(t2s_dir) / f"processed_captions_{split}.p", "rb") as fh:
        tuples = pickle.load(fh)["caption_tuples"]
    shapes, cats, idx, caps = [], [], {}, []
    for inds, category, nrrd_name in tuples:
        words = []
        for ind in inds:
            if ind == 0:
                break
            words.append(vocab[str(int(ind))])
        uid = f"{SYNSET[str(category).lower()]}_{str(nrrd_name).split('.')[0]}"
        if uid not in idx:
            idx[uid] = len(shapes)
            shapes.append(uid)
            cats.append(SYNSET[str(category).lower()])
        caps.append((idx[uid], " ".join(words).replace("\n", "")))
    return shapes, cats, caps


def raw_captions(csv_path: str, uids: List[str]) -> List[Tuple[int, str]]:
    """``(shape index, caption)`` of every non-empty CSV description of the shapes ``uids``."""
    by_model = {}
    with open(csv_path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            by_model.setdefault(row["modelId"], []).append(re.sub(r"\s+", " ", row["description"]).strip())
    caps = []
    for i, uid in enumerate(uids):
        for t in by_model.get(uid.split("_", 1)[1], []):
            if t:
                caps.append((i, t))
    return caps


class NpzClouds:
    """Point clouds of an npz with ``uids`` and ``points`` (N, P, 6: xyz + rgb in [0, 1])."""

    def __init__(self, path: str, n_points: int = 10000):
        d = np.load(path)
        self.pts = d["points"]
        self.row = {str(u): j for j, u in enumerate(d["uids"])}
        self.n_points = n_points

    def has(self, uid: str) -> bool:
        return uid in self.row

    def get(self, uid: str, i: int) -> np.ndarray:
        """(n_points, 6) float32, xyz centred and scaled to the unit sphere; clouds with more points are subsampled
        with ``default_rng(i)`` (``i`` = position of the shape in the evaluated list)."""
        p = np.asarray(self.pts[self.row[uid]], np.float32)
        if self.n_points < len(p):
            p = p[np.random.default_rng(i).choice(len(p), self.n_points, replace=False)]
        return np.concatenate([pc_norm(p[:, :3]), p[:, 3:6]], 1).astype(np.float32)


def split_protocol(t2s_dir: str, csv_path: str, clouds: NpzClouds, split: str = "test"):
    """Shape ids of the evaluated gallery (the split's shapes with a cloud) and the raw captions
    ``(shape index, text)``."""
    uids, _, _ = load_split(t2s_dir, split)
    uids = [u for u in uids if clouds.has(u)]
    return uids, raw_captions(csv_path, uids)


def pr_at_k(sim: torch.Tensor, q_lab: np.ndarray, g_lab: np.ndarray, n: int = 5) -> dict:
    """RR@1, RR@5, NDCG@5 and MRR (%) of the queries (rows of ``sim``) against the gallery (columns)."""
    top = sim.topk(n, dim=-1).indices.cpu().numpy()
    rel = (g_lab[top] == q_lab[:, None]).astype(np.float64)            # (Q, n)
    n_rel = np.bincount(g_lab, minlength=int(max(g_lab.max(), q_lab.max())) + 1)[q_lab]
    ideal = (np.arange(n)[None, :] < np.minimum(n_rel, n)[:, None]).astype(np.float64)
    disc = np.log2(np.arange(1, n + 1) + 1)
    dcg = np.cumsum((2 ** rel - 1) / disc, 1)
    idcg = np.cumsum((2 ** ideal - 1) / disc, 1)
    ndcg = (dcg / idcg).mean(0)
    rr = (np.cumsum(rel, 1) > 0).mean(0)
    order = sim.argsort(dim=-1, descending=True).cpu().numpy()
    first = (g_lab[order] == q_lab[:, None]).argmax(1)
    return {"RR@1": rr[0] * 100, "RR@5": rr[4] * 100, "NDCG@5": ndcg[4] * 100, "MRR": float((1 / (first + 1)).mean() * 100)}


def per_query(sim: torch.Tensor, q_lab: np.ndarray, g_lab: np.ndarray, n: int = 5) -> dict:
    """Per-query RR@1 / RR@5 / NDCG@5 (%) arrays; their means equal :func:`pr_at_k`."""
    top = sim.topk(n, dim=-1).indices.cpu().numpy()
    rel = (g_lab[top] == q_lab[:, None]).astype(np.float64)
    n_rel = np.bincount(g_lab, minlength=int(max(g_lab.max(), q_lab.max())) + 1)[q_lab]
    ideal = (np.arange(n)[None, :] < np.minimum(n_rel, n)[:, None]).astype(np.float64)
    disc = np.log2(np.arange(1, n + 1) + 1)
    ndcg = ((2 ** rel - 1) / disc).sum(1) / ((2 ** ideal - 1) / disc).sum(1)
    hit = np.cumsum(rel, 1) > 0
    return {"RR@1": hit[:, 0] * 100.0, "RR@5": hit[:, n - 1] * 100.0, "NDCG@5": ndcg * 100.0}


def retrieval_metrics(S: torch.Tensor, T: torch.Tensor, t_shape: np.ndarray) -> dict:
    """Both directions over the joint gallery. ``S`` (n_shapes, D), ``T`` (n_captions, D) are L2-normalised here;
    ``t_shape`` = shape index of each caption."""
    S, T = F.normalize(S.float(), dim=-1), F.normalize(T.float(), dim=-1)
    s_lab = np.arange(len(S))
    sim = T @ S.T
    return {"n_shapes": int(len(S)), "n_captions": int(len(t_shape)),
            "T2S": {k: float(v) for k, v in pr_at_k(sim, t_shape, s_lab).items()},
            "S2T": {k: float(v) for k, v in pr_at_k(sim.T.contiguous(), s_lab, t_shape).items()}}


def rankings(S: torch.Tensor, T: torch.Tensor, k: int = 10) -> dict:
    """Top-k ranked gallery indices per query: ``t2s`` (n_captions, k) shape indices, ``s2t`` (n_shapes, k) caption
    indices."""
    S, T = F.normalize(S.float(), dim=-1), F.normalize(T.float(), dim=-1)
    sim = T @ S.T
    return {"t2s": sim.topk(min(k, len(S)), dim=1).indices.numpy().astype(np.int32),
            "s2t": sim.T.topk(min(k, len(T)), dim=1).indices.numpy().astype(np.int32)}
