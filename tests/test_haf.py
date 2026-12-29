import pytest
import torch

from daer.models.haf import HAFConfig, HierarchicalAttentionFusion


def _levels(B=3, D=64, M=(8, 4)):
    return [(torch.randn(B, m, 3), torch.randn(B, m, D)) for m in M]


def test_haf_forward_shapes():
    haf = HierarchicalAttentionFusion(HAFConfig(embed_dim=64, n_heads=4, n_levels=2))
    out = haf(text_tokens=torch.randn(3, 10, 64), point_levels=_levels(), text_mask=torch.ones(3, 10, dtype=torch.long))
    assert out["fused"].shape == (3, 64) and torch.allclose(out["fused"].norm(dim=-1), torch.ones(3), atol=1e-5)
    assert out["level_weights"].shape == (2,) and len(out["per_level"]) == 2


def test_haf_level_weights_sum_to_one():
    w = HierarchicalAttentionFusion(HAFConfig(embed_dim=32, n_heads=4, n_levels=3)).level_weights()
    assert torch.isclose(w.sum(), torch.tensor(1.0), atol=1e-5)


def test_haf_ignores_padded_text_tokens():
    torch.manual_seed(0)
    haf = HierarchicalAttentionFusion(HAFConfig(embed_dim=32, n_heads=4, n_levels=2)).eval()
    lv = _levels(B=1, D=32)
    text = torch.randn(1, 6, 32)
    mask = torch.tensor([[1, 1, 1, 0, 0, 0]])
    a = haf(text_tokens=text, point_levels=lv, text_mask=mask)["fused"]
    text[:, 3:] = torch.randn(1, 3, 32)
    b = haf(text_tokens=text, point_levels=lv, text_mask=mask)["fused"]
    assert torch.allclose(a, b, atol=1e-6)


def test_haf_rejects_wrong_level_count():
    haf = HierarchicalAttentionFusion(HAFConfig(embed_dim=32, n_heads=4, n_levels=3))
    with pytest.raises(ValueError):
        haf(text_tokens=torch.randn(1, 4, 32), point_levels=_levels(B=1, D=32))
