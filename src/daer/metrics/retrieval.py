"""In-batch retrieval metric of the training validation step."""
from __future__ import annotations

import torch
import torch.nn.functional as F


@torch.no_grad()
def recall_at_k(query: torch.Tensor, gallery: torch.Tensor, k: int = 1) -> torch.Tensor:
    """Share of queries whose own gallery row (``query[i]`` matches ``gallery[i]``) is among the top ``k`` cosine
    neighbours."""
    q = F.normalize(query, dim=-1)
    g = F.normalize(gallery, dim=-1)
    topk = (q @ g.T).topk(min(k, g.size(0)), dim=-1).indices
    target = torch.arange(q.size(0), device=q.device).unsqueeze(-1)
    return (topk == target).any(dim=-1).float().mean()
