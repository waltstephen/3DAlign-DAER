import torch

from daer.utils.geometry import cluster_pool, farthest_point_sample, knn, pairwise_sq_dist


def test_pairwise_sq_dist_symmetry_and_zero_diagonal():
    a = torch.randn(1, 5, 3)
    d = pairwise_sq_dist(a, a)
    assert d.shape == (1, 5, 5)
    assert torch.allclose(d, d.transpose(-1, -2), atol=1e-5)
    assert torch.allclose(d.diagonal(dim1=-2, dim2=-1), torch.zeros(1, 5), atol=1e-5)


def test_fps_returns_k_unique_indices():
    pts = torch.randn(2, 128, 3)
    idx = farthest_point_sample(pts, 16)
    assert idx.shape == (2, 16)
    for b in range(2):
        assert idx[b].unique().numel() == 16


def test_knn_shapes_and_nearest_is_self():
    pts = torch.randn(1, 50, 3)
    idx = knn(pts, pts[:, :8], 5)
    assert idx.shape == (1, 8, 5)
    assert torch.equal(idx[0, :, 0], torch.arange(8))


def test_cluster_pool_shapes():
    pts = torch.randn(1, 128, 3)
    feats = torch.randn(1, 128, 32)
    c_xyz, c_feats = cluster_pool(pts, feats, k_centroids=16, k_neighbours=8)
    assert c_xyz.shape == (1, 16, 3)
    assert c_feats.shape == (1, 16, 32)
