import torch
import torch.nn.functional as F

from daer.losses.contrastive import bidirectional_infonce, gathered_infonce


def test_infonce_is_lower_for_aligned_pairs():
    torch.manual_seed(0)
    a = torch.randn(16, 32)
    b = a + 0.01 * torch.randn_like(a)
    aligned = bidirectional_infonce(a, b).item()
    shuffled = bidirectional_infonce(a, b[torch.randperm(16)]).item()
    assert aligned < shuffled


def test_infonce_matches_reference():
    torch.manual_seed(0)
    a, b = torch.randn(8, 16), torch.randn(8, 16)
    an, bn = F.normalize(a, dim=-1), F.normalize(b, dim=-1)
    t = torch.arange(8)
    ref = 0.5 * (F.cross_entropy(10.0 * an @ bn.T, t) + F.cross_entropy(10.0 * bn @ an.T, t))
    assert torch.allclose(bidirectional_infonce(a, b, logit_scale=10.0), ref, atol=1e-6)


def test_gathered_infonce_single_process_equals_in_batch():
    torch.manual_seed(0)
    a, b = torch.randn(8, 16), torch.randn(8, 16)
    assert torch.allclose(gathered_infonce(a, b, 10.0), bidirectional_infonce(a, b, logit_scale=10.0), atol=1e-6)
