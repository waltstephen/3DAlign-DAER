"""Hierarchical Attention Fusion (HAF): the token-level training branch of 3DAlign-DAER.

For every geometric level ``l`` (point tokens ``P_l`` of the 512 Uni3D patches and of coarser FPS + kNN levels),
a pre-norm cross-attention block lets the level's point tokens attend to the caption's text tokens (padding
masked), followed by a residual MLP; the attended tokens are mean-pooled per level. The levels are mixed with
``softmax(level_logits / temperature)`` (both learned) and layer-normalised; the L2-normalised result ``fused`` is
trained with an InfoNCE loss against the global text embedding (weight ``haf_weight``). HAF is used in training
only; the evaluated 3D embedding is the DAP pooling (:mod:`daer.models.dap`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class HAFConfig:
    embed_dim: int = 1024
    n_heads: int = 8
    dropout: float = 0.1
    n_levels: int = 3
    temperature_init: float = 1.0


class _LevelBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, dropout: float):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_k = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads=n_heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Linear(4 * dim, dim),
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        *,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        qn = self.norm_q(q)
        kn = self.norm_k(k)
        out, _ = self.attn(qn, kn, kn, key_padding_mask=key_padding_mask, need_weights=False)
        out = q + out
        out = out + self.ff(out)
        return out


class HierarchicalAttentionFusion(nn.Module):
    def __init__(self, cfg: HAFConfig):
        super().__init__()
        self.cfg = cfg
        self.levels = nn.ModuleList(
            [_LevelBlock(cfg.embed_dim, cfg.n_heads, cfg.dropout) for _ in range(cfg.n_levels)]
        )
        # learned fusion weights over the levels (softmax with a learned temperature)
        self.level_logits = nn.Parameter(torch.zeros(cfg.n_levels))
        self.log_temperature = nn.Parameter(torch.tensor(math.log(cfg.temperature_init)))
        self.out_norm = nn.LayerNorm(cfg.embed_dim)

    def level_weights(self) -> torch.Tensor:
        return F.softmax(self.level_logits / self.log_temperature.exp().clamp(min=1e-3), dim=-1)

    def forward(
        self,
        text_tokens: torch.Tensor,                # (B, L, D)
        point_levels: List[Tuple[torch.Tensor, torch.Tensor]],  # [(xyz, feats), ...]
        *,
        text_mask: Optional[torch.Tensor] = None,
    ) -> dict:
        if len(point_levels) != len(self.levels):
            raise ValueError(
                f"expected {len(self.levels)} point levels, got {len(point_levels)}"
            )
        key_pad = None
        if text_mask is not None:
            # key_padding_mask has True where padding.
            key_pad = (text_mask == 0)

        per_level = []
        for (_, feats), block in zip(point_levels, self.levels):
            # point tokens of the level (queries) attend to the text tokens (keys / values)
            x = block(feats, text_tokens, key_padding_mask=key_pad)
            per_level.append(x.mean(dim=1))  # (B, D)

        w = self.level_weights()                 # (n_levels,)
        stacked = torch.stack(per_level, dim=1)  # (B, n_levels, D)
        fused = (stacked * w.view(1, -1, 1)).sum(dim=1)
        fused = self.out_norm(fused)
        return {
            "fused": F.normalize(fused, dim=-1),
            "level_weights": w,
            "per_level": per_level,
        }
