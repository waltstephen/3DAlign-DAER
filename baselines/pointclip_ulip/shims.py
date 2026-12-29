"""Pure-PyTorch versions of the compiled CUDA extensions imported by the PointCLIP V2 and ULIP code, installed into
``sys.modules`` before the official modules are imported:

* ``torch_scatter.scatter(src, index, dim, out, reduce="max")`` (PointCLIP V2 realistic projection):
  ``out.scatter_reduce_(dim, index, src, "amax", include_self=True)`` = torch_scatter's max with a given ``out``.
* ``pointnet2_ops.pointnet2_utils.furthest_point_sample`` / ``gather_operation`` (ULIP PointBERT grouping): the
  greedy algorithm of the CUDA kernel (first index 0, then repeatedly the point farthest from the selected set).
* ``knn_cuda.KNN``: built at import time by ULIP ``dvae.py``; the PointBERT encoder never calls it.
"""
from __future__ import annotations

import sys
import types

import torch


def _scatter(src, index, dim=-1, out=None, dim_size=None, reduce="sum"):
    if reduce != "max" or out is None:
        raise NotImplementedError("torch_scatter: only reduce='max' with out (PointCLIP V2 usage)")
    return out.scatter_reduce_(dim, index, src.to(out.dtype), "amax", include_self=True)


def furthest_point_sample(xyz: torch.Tensor, n: int) -> torch.Tensor:
    """(B, N, 3) -> (B, n) int32 indices, first index 0 (pointnet2_ops semantics)."""
    B, N, _ = xyz.shape
    idx = torch.zeros(B, n, dtype=torch.long, device=xyz.device)
    dist = torch.full((B, N), 1e10, device=xyz.device, dtype=torch.float32)
    far = torch.zeros(B, dtype=torch.long, device=xyz.device)
    ar = torch.arange(B, device=xyz.device)
    pts = xyz.float()
    for i in range(n):
        idx[:, i] = far
        dist = torch.minimum(dist, ((pts - pts[ar, far].unsqueeze(1)) ** 2).sum(-1))
        far = dist.argmax(-1)
    return idx.int()


def gather_operation(features: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """features (B, C, N), idx (B, n) -> (B, C, n)."""
    return features.gather(2, idx.long().unsqueeze(1).expand(-1, features.size(1), -1))


class _KNN:
    def __init__(self, k, transpose_mode=False):
        self.k = k

    def __call__(self, *a, **kw):
        raise NotImplementedError("knn_cuda is not used by the PointBERT encoder")


def install() -> None:
    ts = types.ModuleType("torch_scatter")
    ts.scatter = _scatter
    sys.modules.setdefault("torch_scatter", ts)
    p2u = types.ModuleType("pointnet2_ops.pointnet2_utils")
    p2u.furthest_point_sample = furthest_point_sample
    p2u.gather_operation = gather_operation
    p2 = types.ModuleType("pointnet2_ops")
    p2.pointnet2_utils = p2u
    sys.modules.setdefault("pointnet2_ops", p2)
    sys.modules.setdefault("pointnet2_ops.pointnet2_utils", p2u)
    kc = types.ModuleType("knn_cuda")
    kc.KNN = _KNN
    sys.modules.setdefault("knn_cuda", kc)
