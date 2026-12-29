"""Contrastive losses: symmetric InfoNCE, in-batch or with negatives gathered across GPUs."""
from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn.functional as F


def bidirectional_infonce(a: torch.Tensor, b: torch.Tensor, *, logit_scale: torch.Tensor | float = 1.0) -> torch.Tensor:
    """CLIP-style symmetric InfoNCE between the L2-normalised rows of ``a`` and ``b`` (B, D); row i of ``a`` is the
    positive of row i of ``b``."""
    a = F.normalize(a, dim=-1)
    b = F.normalize(b, dim=-1)
    logits = logit_scale * (a @ b.T)
    target = torch.arange(a.size(0), device=a.device)
    return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target))


def _gather_keep_local(x: torch.Tensor) -> torch.Tensor:
    """All-gather ``x`` (B, D) across ranks; the local slice keeps its autograd graph."""
    if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() == 1:
        return x
    parts = [torch.empty_like(x) for _ in range(dist.get_world_size())]
    dist.all_gather(parts, x.detach().contiguous())
    parts[dist.get_rank()] = x
    return torch.cat(parts, dim=0)


def gathered_infonce(a: torch.Tensor, b: torch.Tensor, logit_scale) -> torch.Tensor:
    """Symmetric InfoNCE of the local rows against the rows of every rank (OpenCLIP's ``gather_with_grad=False``
    scheme): the global batch provides the negatives, gradients flow through the local rows. Equals
    :func:`bidirectional_infonce` on a single process."""
    a = F.normalize(a, dim=-1)
    b = F.normalize(b, dim=-1)
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return bidirectional_infonce(a, b, logit_scale=logit_scale)
    a_all, b_all = _gather_keep_local(a), _gather_keep_local(b)
    target = torch.arange(a.size(0), device=a.device) + dist.get_rank() * a.size(0)
    return 0.5 * (F.cross_entropy(logit_scale * a @ b_all.T, target)
                  + F.cross_entropy(logit_scale * b @ a_all.T, target))
