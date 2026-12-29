"""Exact text-to-3D search, hubness offsets, the ERS score fusion and recall metrics.

All scores are inner products of L2-normalised embeddings (cosine). The hubness offset h(o) of a gallery object o is
the log-sum-exp (scale ``beta``) of its similarities to a bank of captions of objects outside the gallery; the
hub-corrected stage-1 score is ``s1 = cos - c * h(o)``, a per-object additive term, so it stays one inner-product
search (exact here, or any index after the MIPS-to-L2 transform of :mod:`daer.retrieval.ann`).
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
import torch


@torch.no_grad()
def topk_inner(Q: torch.Tensor, G: torch.Tensor, k: int, *, offset: Optional[torch.Tensor] = None,
               q_chunk: int = 1024, g_chunk: int = 1 << 20, exclude: Optional[torch.Tensor] = None
               ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Top-k of ``Q @ G.T + offset`` (``offset``: per-gallery-row additive term), chunked over queries and gallery.
    ``Q`` / ``G`` live on the same device; scores are accumulated in fp32. ``exclude``: (nq,) gallery row to drop
    per query (-1 = none). Returns (scores fp32, indices int64) on the device of ``Q``."""
    nq, ng = Q.size(0), G.size(0)
    out_s, out_i = [], []
    for a in range(0, nq, q_chunk):
        q = Q[a:a + q_chunk]
        best_s = best_i = None
        for b in range(0, ng, g_chunk):
            s = (q @ G[b:b + g_chunk].T).float()
            if offset is not None:
                s += offset[b:b + g_chunk].float()[None]
            if exclude is not None:
                ex = exclude[a:a + q_chunk] - b
                m = (ex >= 0) & (ex < s.size(1))
                s[m.nonzero().squeeze(1), ex[m]] = float("-inf")
            ts, ti = s.topk(min(k, s.size(1)), dim=1)
            ti = ti + b
            if best_s is None:
                best_s, best_i = ts, ti
            else:
                cs, ci = torch.cat([best_s, ts], 1), torch.cat([best_i, ti], 1)
                best_s, j = cs.topk(k, dim=1)
                best_i = ci.gather(1, j)
        out_s.append(best_s)
        out_i.append(best_i)
    return torch.cat(out_s), torch.cat(out_i)


@torch.no_grad()
def hub_offsets(G: torch.Tensor, bank: torch.Tensor, beta: float = 56.0, g_chunk: int = 8192,
                b_chunk: int = 1 << 18) -> np.ndarray:
    """h(o) = log-sum-exp_b(beta * <o, b>) / beta of every gallery row over the caption bank ``bank`` (nb, d), as a
    float32 array (ng,). Bank chunks are merged with ``logaddexp``."""
    out = []
    for a in range(0, G.size(0), g_chunk):
        g = G[a:a + g_chunk]
        lse = None
        for c in range(0, bank.size(0), b_chunk):
            s = (g @ bank[c:c + b_chunk].T).float()
            v = torch.logsumexp(beta * s, dim=1)
            lse = v if lse is None else torch.logaddexp(lse, v)
        out.append((lse / beta).cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def target_rank(Q: torch.Tensor, G: torch.Tensor, gt: np.ndarray, ranked: np.ndarray,
                offset: Optional[torch.Tensor] = None, chunk: int = 1 << 16) -> np.ndarray:
    """1-based rank of each query's target row ``gt`` under ``Q @ G.T + offset``. Inside the returned list ``ranked``
    (nq, k) it is the list position; beyond it, 1 + the number of other gallery rows scoring strictly higher (fp32)."""
    hit = ranked == gt[:, None]
    rank = np.where(hit.any(1), hit.argmax(1) + 1, 0).astype(np.int64)
    miss = np.nonzero(rank == 0)[0]
    if len(miss):
        q = Q[torch.from_numpy(miss).to(Q.device)].float()
        t = torch.from_numpy(gt[miss]).to(Q.device)
        st = (q * G[t].float()).sum(1) + (0 if offset is None else offset[t].float())
        cnt = torch.zeros(len(miss), dtype=torch.long, device=Q.device)
        rows = torch.arange(len(miss), device=Q.device)
        for b in range(0, G.size(0), chunk):
            s = q @ G[b:b + chunk].float().T
            if offset is not None:
                s += offset[b:b + chunk].float()[None]
            own = (t >= b) & (t < b + s.size(1))
            s[rows[own], t[own] - b] = float("-inf")       # the target never outranks itself
            cnt += (s > st[:, None]).sum(1)
        rank[miss] = np.maximum(cnt.cpu().numpy() + 1, ranked.shape[1] + 1)
    return rank


def recall_at(ranked: np.ndarray, gt: np.ndarray, ks: Sequence[int] = (1, 5, 10)) -> dict:
    """R@k in percent with instance relevance: ``ranked`` (nq, K) gallery rows, ``gt`` (nq,) the single relevant
    row of each query."""
    hit = ranked == gt[:, None]
    return {f"R@{k}": float(hit[:, :k].any(1).mean() * 100) for k in ks if k <= ranked.shape[1]}


def ers_ranking(idx: np.ndarray, rr: np.ndarray, s1: np.ndarray, cos: np.ndarray, K: int = 200, w: float = 100.0,
                lam: float = 10.0) -> np.ndarray:
    """ERS ranking of the stage-1 shortlist ``idx`` (nq, kmax), ordered by ``s1``: the top-K candidates of each row are
    re-ordered by the fused score ``rr - lam * (cos - s1) + w * s1`` (re-ranker score ``rr``, raw cosine ``cos``,
    hub-corrected stage-1 score ``s1``; ``cos - s1`` is the candidate's hub term c * h(o)); candidates below K keep
    their stage-1 order."""
    s = rr[:, :K] + w * s1[:, :K]
    s = s - lam * (cos[:, :K] - s1[:, :K])
    o = np.argsort(-s, axis=1, kind="stable")
    return np.concatenate([np.take_along_axis(idx[:, :K], o, 1), idx[:, K:]], 1)
