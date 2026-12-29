import torch

from daer.metrics.retrieval import recall_at_k


def test_recall_perfect_match():
    a = torch.eye(8)
    assert recall_at_k(a, a.clone(), k=1).item() == 1.0


def test_recall_random_is_low():
    torch.manual_seed(0)
    a = torch.randn(128, 32)
    b = torch.randn(128, 32)
    assert recall_at_k(a, b, k=1).item() < 0.2


def test_recall_grows_with_k():
    torch.manual_seed(0)
    a = torch.randn(64, 16)
    b = a + 0.8 * torch.randn_like(a)
    assert recall_at_k(a, b, k=5).item() >= recall_at_k(a, b, k=1).item()
