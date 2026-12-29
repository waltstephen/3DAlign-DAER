"""Point-cloud geometry in pure PyTorch (no CUDA extension): FPS, kNN, grouping and FPS + kNN max-pooling."""
from __future__ import annotations

from typing import Tuple

import torch


def pairwise_sq_dist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Pairwise squared distance. ``(B, N, 3) × (B, M, 3) → (B, N, M)``."""
    a2 = (a * a).sum(-1, keepdim=True)
    b2 = (b * b).sum(-1, keepdim=True).transpose(-1, -2)
    return (a2 + b2 - 2 * a @ b.transpose(-1, -2)).clamp_min(0.0)


def farthest_point_sample(points: torch.Tensor, k: int) -> torch.Tensor:
    """FPS returning ``(B, k)`` long indices into ``points``."""
    B, N, _ = points.shape
    device = points.device
    idx = torch.zeros(B, k, dtype=torch.long, device=device)
    dist = torch.full((B, N), float("inf"), device=device)
    farthest = torch.zeros(B, dtype=torch.long, device=device)
    for i in range(k):
        idx[:, i] = farthest
        centroid = points[torch.arange(B, device=device), farthest].unsqueeze(1)
        d = ((points - centroid) ** 2).sum(-1)
        dist = torch.minimum(dist, d)
        farthest = torch.argmax(dist, dim=-1)
    return idx


def knn(points: torch.Tensor, queries: torch.Tensor, k: int) -> torch.Tensor:
    """k-nearest-neighbour indices from ``queries`` into ``points``.

    Returns ``(B, M, k)`` long indices. ``points``: ``(B, N, 3)``.
    """
    d = pairwise_sq_dist(queries, points)
    return d.topk(k, dim=-1, largest=False).indices


def group_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Gather per-query neighbour sets.

    ``points``: ``(B, N, C)``, ``idx``: ``(B, M, K)`` → ``(B, M, K, C)``.
    """
    B, _, C = points.shape
    M, K = idx.shape[1], idx.shape[2]
    idx_exp = idx.reshape(B, M * K, 1).expand(-1, -1, C)
    return points.gather(1, idx_exp).view(B, M, K, C)


def cluster_pool(points: torch.Tensor, features: torch.Tensor, k_centroids: int, k_neighbours: int
                 ) -> Tuple[torch.Tensor, torch.Tensor]:
    """FPS centroids + knn grouping + max-pool features.

    Returns (centroid_xyz, centroid_feats) with shapes ``(B, k_c, 3)`` and
    ``(B, k_c, C)``.
    """
    B, N, _ = points.shape
    c_idx = farthest_point_sample(points, k_centroids)
    centroids = points.gather(1, c_idx.unsqueeze(-1).expand(-1, -1, 3))
    neigh_idx = knn(points, centroids, k_neighbours)
    grouped = group_points(features, neigh_idx)
    pooled = grouped.max(dim=2).values
    return centroids, pooled
