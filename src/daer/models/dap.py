"""Dynamic attention pooling (DAP): the 3D embedding of 3DAlign-DAER.

The point embedding is a text-independent attention pooling over a hierarchy of point-token groups, so gallery
embeddings can be computed once and indexed. For every source tower (``student`` = the fine-tuned Uni3D-g tower,
``teacher`` = the frozen copy of its initial top blocks) the groups are the CLS embedding, the 512 patch tokens and
coarser levels (``levels``: FPS centroids, each the mean of its k nearest tokens of the previous level), all in the
joint space of the tower's projection. With ``n_queries`` learned queries ``q_k``:

* within a group: ``p_kgi = softmax_i(q_k . W_K LN(x_gi) / sqrt(d_k))``, ``U_kg = sum_i p_kgi normalize(x_gi)``
  (``within: mean`` replaces the learned attention by the plain mean of the normalised tokens);
* between groups: ``pi_kg = softmax_g(B_kg + C_kg)``: ``B`` is a gate learned by gradient (``gate_trainable``),
  ``C`` the calibration buffer that only the MCTS attention policy edits (:mod:`daer.mcts.attention`); ``C = 0`` is
  the initial attention ``A_initial``;
* embedding: ``E = normalize(mean_k sum_g pi_kg U_kg)``. DAP has no projection head: the values are the towers' own
  joint-space tokens.

The external reward of the policy (``R_ext``) is :func:`category_score` of the DAP embeddings of the reward set.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from daer.utils.geometry import farthest_point_sample, group_points, knn


@dataclass
class DAPConfig:
    n_queries: int = 8
    key_dim: int = 256
    sources: Sequence[str] = ("student", "teacher")
    levels: Sequence[Sequence[int]] = ((128, 8), (32, 8))   # (centroids, neighbours), each pooled from the previous
    lr: float = 2e-3                     # learning rate of the queries / keys
    gate_lr: float = 1e-2                # learning rate of the gate B
    gate_init: str = "equal"             # equal (1/G per group) | cls (0.9 shared by the CLS groups)
    gate_trainable: bool = True          # B learned by gradient (phase 1b); false = frozen (phase 2)
    within: str = "attention"            # within-group pooling: learned attention | mean
    # --- MCTS attention policy ---
    mcts_start_step: int = 1_000_000_000  # global step from which the policy searches (default: never)
    search_every: int = 10               # one search every N global steps
    mcts: Dict = field(default_factory=dict)       # daer.mcts.attention.AttnMCTSConfig fields
    alpha: float = 0.5                   # R = alpha * R_int + (1 - alpha) * R_ext
    reward_norm: str = "search"          # none | search (each term / its spread over the root actions, clip +-2)
    reward_floor: Sequence[float] = (1e-3, 1e-3)   # minimum spreads of R_int [nats] and R_ext [score]
    accept_positive: bool = True         # apply the chosen root action only if its own reward is > 0
    ext_metric: str = "mean"             # R_ext score: mean of R@1 / R@5 / mAP | r1 | r5 | map
    reward_sets: Sequence[str] = ("shapenet_cat",)  # daer.data.reward_sets
    reward_root: str = ""                # packed corpus of the reward set ('' = the training corpus)
    reward_meta_dir: str = ""            # Uni3D labels / templates ('' = configs/uni3d_meta)
    reward_per_class: int = 20           # objects per category
    reward_refresh: int = 10             # re-embed the reward-set tokens every N global steps
    reward_batch: int = 32               # batch size of that embedding
    reward_t2s_shapes: int = 300         # key of the released run hparams; not read
    seed: int = 0


def group_layout(sources: Sequence[str], n_patches: int, levels: Sequence[Sequence[int]]) -> Tuple[List[str], List[int]]:
    """Group names ``<source>/<cls|pN>`` and sizes, per source: CLS, patches, coarser levels."""
    names, sizes = [], []
    for s in sources:
        names += [f"{s}/cls", f"{s}/p{n_patches}"] + [f"{s}/p{n}" for n, _ in levels]
        sizes += [1, n_patches] + [int(n) for n, _ in levels]
    return names, sizes


def pyramid(center: torch.Tensor, levels: Sequence[Sequence[int]]) -> List[torch.Tensor]:
    """Neighbour indices of the coarser levels: level l groups the ``k`` nearest level-(l-1) points of each FPS
    centroid. Returns one ``(B, n_l, k_l)`` index tensor per level (into the previous level)."""
    out, cur = [], center.float()
    for n_c, k in levels:
        idx = farthest_point_sample(cur, int(n_c))
        cent = cur.gather(1, idx.unsqueeze(-1).expand(-1, -1, 3))
        out.append(knn(cur, cent, int(k)))
        cur = cent
    return out


def level_tokens(tokens: torch.Tensor, idx: List[torch.Tensor]) -> List[torch.Tensor]:
    """Tokens of the coarser levels: mean of the grouped tokens of the previous level."""
    out, cur = [], tokens
    for nidx in idx:
        cur = group_points(cur, nidx).mean(dim=2)
        out.append(cur)
    return out


class DAPPool(nn.Module):
    def __init__(self, cfg: DAPConfig, dim: int, group_names: Sequence[str], group_sizes: Sequence[int]):
        super().__init__()
        self.cfg = cfg
        self.group_names = list(group_names)
        self.group_sizes = [int(s) for s in group_sizes]
        nq, dk, G = cfg.n_queries, cfg.key_dim, len(group_sizes)
        self.query = nn.Parameter(torch.randn(nq, dk) / math.sqrt(dk))
        self.key_norm = nn.LayerNorm(dim)
        self.key = nn.Linear(dim, dk)
        if cfg.within == "mean":
            # no learned within-group attention: the parameters stay (same state-dict layout) but are frozen
            for p in (self.query, *self.key_norm.parameters(), *self.key.parameters()):
                p.requires_grad_(False)
        if cfg.gate_init == "equal":
            prior = torch.full((G,), 1.0 / G)
        elif cfg.gate_init == "cls":
            is_cls = torch.tensor([n.endswith("/cls") for n in self.group_names])
            prior = torch.where(is_cls, 0.9 / is_cls.sum(), 0.1 / max(1, int((~is_cls).sum())))
        else:
            raise KeyError(f"unknown gate_init {cfg.gate_init!r}")
        self.gate = nn.Parameter(prior.log().expand(nq, G).clone(), requires_grad=cfg.gate_trainable)
        self.register_buffer("calib", torch.zeros(nq, G))

    def no_decay_names(self) -> set:
        return {"query", "gate"}

    def group_values(self, groups: Sequence[torch.Tensor]) -> torch.Tensor:
        """Within-group pooling (independent of the calibration): ``U`` of shape ``(B, n_q, G, D)``."""
        nq, scale = self.query.size(0), 1.0 / math.sqrt(self.query.size(1))
        out = []
        for x in groups:
            v = F.normalize(x.float(), dim=-1)
            if x.size(1) == 1 or self.cfg.within == "mean":
                out.append(v.mean(1, keepdim=True).expand(-1, nq, -1))
                continue
            k = self.key(self.key_norm(x.float()))
            p = torch.softmax(torch.einsum("qd,bnd->bqn", self.query, k).float() * scale, dim=-1)
            out.append(torch.einsum("bqn,bnd->bqd", p.to(v.dtype), v))
        return torch.stack(out, dim=2)

    def mass(self, calib: torch.Tensor) -> torch.Tensor:
        """Between-group attention ``pi`` (n_q, G) under a calibration ``C``."""
        return torch.softmax(self.gate.float() + calib.to(self.gate.device).float(), dim=-1)

    def mix(self, U: torch.Tensor, calib: torch.Tensor) -> Dict[str, torch.Tensor]:
        pi = self.mass(calib)
        emb = torch.einsum("qg,bqgd->bd", pi.to(U.dtype), U).float() / pi.size(0)
        return {"embed": F.normalize(emb, dim=-1), "mass": pi.mean(0)}

    def forward(self, groups: Sequence[torch.Tensor]) -> Dict[str, torch.Tensor]:
        return self.mix(self.group_values(groups), self.calib)


def mean_average_precision(sim: torch.Tensor, rel: torch.Tensor) -> torch.Tensor:
    """``sim`` / ``rel``: (Q, G) scores and binary relevance; mean over queries with >= 1 relevant item."""
    order = sim.argsort(dim=1, descending=True)
    r = rel.gather(1, order).float()
    hits = r.cumsum(1)
    prec = hits / torch.arange(1, r.size(1) + 1, device=r.device).float()
    n_rel = r.sum(1)
    ap = (prec * r).sum(1) / n_rel.clamp(min=1)
    return ap[n_rel > 0].mean()


def category_score(P: torch.Tensor, T: torch.Tensor, y: torch.Tensor, metric: str = "mean") -> torch.Tensor:
    """Category retrieval between object embeddings ``P`` (N, D) and class embeddings ``T`` (C, D) with labels ``y``:
    3D -> class R@1 and R@5 (zero-shot accuracy) and class -> 3D mAP; ``mean`` = their mean, ``r1`` / ``r5`` /
    ``map`` = one of them."""
    sim = P @ T.T
    top = sim.topk(min(5, T.size(0)), dim=1).indices
    rel = torch.arange(T.size(0), device=y.device)[:, None] == y[None, :]
    parts = {"r1": (top[:, 0] == y).float().mean(), "r5": (top == y[:, None]).any(1).float().mean(),
             "map": mean_average_precision(sim.T, rel)}
    return sum(parts.values()) / len(parts) if metric == "mean" else parts[metric]
