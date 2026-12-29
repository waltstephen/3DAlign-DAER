"""Uni3D point tower port (daer.models.uni3d_point): shapes, freezing, the frozen teacher copy, weight loading."""
import torch

from daer.models.uni3d_point import Uni3DConfig, Uni3DPointEncoder, furthest_point_sample
from daer.utils.geometry import farthest_point_sample

CFG = dict(pc_model="vit_tiny_patch16_224", pc_feat_dim=192, embed_dim=64, pc_encoder_dim=64, num_group=32,
           group_size=16, n_frozen_blocks=10)


def test_forward_shapes_and_frozen_blocks():
    torch.manual_seed(0)
    enc = Uni3DPointEncoder(Uni3DConfig(**CFG))
    out = enc(torch.randn(2, 256, 3), torch.rand(2, 256, 3))
    assert out["center"].shape == (2, 32, 3) and out["global"].shape == (2, 64) and out["tokens"].shape == (2, 32, 64)
    trainable = {n.split(".")[0] + "." + n.split(".")[1] for n, p in enc.named_parameters() if p.requires_grad}
    assert trainable == {"visual.blocks", "visual.norm", "trans2embed.weight", "trans2embed.bias"}
    assert all(not p.requires_grad for p in enc.visual.blocks[:10].parameters())
    assert all(p.requires_grad for p in enc.visual.blocks[10:].parameters())


def test_teacher_equals_student_at_init_and_stays_frozen():
    torch.manual_seed(0)
    enc = Uni3DPointEncoder(Uni3DConfig(**CFG))
    enc.enable_teacher()
    enc.eval()
    out = enc(torch.randn(2, 256, 3), torch.rand(2, 256, 3), teacher=True)
    assert torch.allclose(out["teacher_global"], out["global"], atol=1e-5)
    assert torch.allclose(out["teacher_tokens"], out["tokens"], atol=1e-5)
    assert not any(p.requires_grad for p in enc.teacher.parameters())
    enc.train()
    assert not enc.teacher.training and not enc.encoder.training and enc.visual.blocks[-1].training


def test_load_uni3d_state_dict(tmp_path):
    torch.manual_seed(0)
    src = Uni3DPointEncoder(Uni3DConfig(**CFG))
    sd = {f"module.point_encoder.{k}": v for k, v in src.state_dict().items()}
    sd["module.logit_scale"] = torch.tensor(4.0)                                 # non-tower keys are skipped
    torch.save({"module": sd}, tmp_path / "model.pt")
    dst = Uni3DPointEncoder(Uni3DConfig(**CFG, ckpt=str(tmp_path / "model.pt")))
    for k, v in src.state_dict().items():
        if k.startswith("visual.cls_token"):                                      # timm image token, unused
            continue
        assert torch.equal(dst.state_dict()[k], v), k
    pts, rgb = torch.randn(1, 256, 3), torch.rand(1, 256, 3)
    assert torch.allclose(src.eval()(pts, rgb)["global"], dst.eval()(pts, rgb)["global"])


def test_furthest_point_sample_matches_geometry_fps():
    pts = torch.randn(2, 200, 3)
    idx = furthest_point_sample(pts, 16)
    assert idx[:, 0].eq(0).all() and all(idx[b].unique().numel() == 16 for b in range(2))
    assert torch.equal(idx, farthest_point_sample(pts, 16))
