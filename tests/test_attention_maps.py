"""Attention maps: DAP token weights, patch -> point mapping, attention hook (scripts/attention_maps.py) and the figure
drawn from the attention-map JSON (paper/make_attention_maps.py)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import attention_maps as am  # noqa: E402
from daer.config import build_module  # noqa: E402
from daer.models.dap import pyramid  # noqa: E402


def test_to_patches_hand_checked():
    names = ["student/cls", "student/p4", "student/p2"]
    weights = [torch.tensor([[0.3]]), torch.tensor([[0.1, 0.1, 0.1, 0.1]]), torch.tensor([[0.2, 0.1]])]
    idx = [torch.tensor([[[0, 1], [2, 3]]])]            # level p2: token 0 = patches {0, 1}, token 1 = {2, 3}
    a = am.to_patches(weights, names, idx, 4, [[2, 2]])
    assert torch.allclose(a, torch.tensor([[0.2, 0.2, 0.15, 0.15]]))      # CLS weight is not mapped


def test_patch_to_points():
    center = torch.tensor([[0.0, 0, 0], [10.0, 0, 0]])
    xyz = torch.tensor([[0.0, 0, 0], [1, 0, 0], [9, 0, 0], [5.1, 0, 0], [4, 0, 0], [-20, 0, 0]])
    # 3-NN patches: {0, 1, 4} and {2, 3, 4}; point 4 in both (mean), point 5 in none (nearest centre 0)
    w = am.patch_to_points(torch.tensor([1.0, 3.0]), center, xyz, 3)
    assert torch.allclose(w, torch.tensor([1.0, 1, 3, 3, 2, 1]))


@pytest.mark.parametrize("within", ["attention", "mean"])
def test_dap_token_weights_rederive_embedding(small_config, within):
    torch.manual_seed(0)
    module = build_module(small_config(dap={"within": within})).eval()
    with torch.no_grad():
        module.dap_pool.calib.normal_()                 # a non-trivial policy calibration
    pts = torch.rand(2, 256, 6)
    with torch.no_grad():
        e_ref = module.encode_points(pts, levels=False)["global"].float()
        hook = am.LastBlockAttention(module.point_encoder.visual.blocks[-1])
        pc = module.point_encoder(pts[..., :3].contiguous(), pts[..., 3:].contiguous(), return_tokens=True,
                                  teacher=True)
        a_cls, cls_self = hook.cls_to_patch(), hook.cls_self()
        hook.remove()
        weights, e_dap, pi = am.dap_token_weights(module, pc)
        idx = pyramid(pc["center"], module.dap_cfg.levels)
        a = am.to_patches(weights, module.dap_pool.group_names, idx, pc["center"].size(1), module.dap_cfg.levels)
        e_after = module.encode_points(pts, levels=False)["global"].float()
    assert (e_dap * e_ref).sum(-1).min() > 0.9999
    assert torch.allclose(e_after, e_ref, atol=1e-6)                          # hook removed, model unchanged
    assert torch.allclose(pi.sum(-1), torch.ones(pi.size(0)))
    total = sum(w.sum(1) for w in weights)
    assert torch.allclose(total, torch.ones(2), atol=1e-5)                  # weights of all tokens sum to 1
    cls = sum(w.sum(1) for n, w in zip(module.dap_pool.group_names, weights) if n.endswith("/cls"))
    assert a.shape == (2, 32) and torch.allclose(a.sum(1), 1 - cls, atol=1e-5)
    assert a_cls.shape == (2, 32) and torch.allclose(a_cls.sum(1) + cls_self, torch.ones(2), atol=1e-5)


def attention_json(n_obj: int = 2, n_pts: int = 120) -> dict:
    """Attention-map JSON of the schema written by scripts/attention_maps.py, random content."""
    rng = np.random.default_rng(0)
    groups = ["student/cls", "student/p512", "student/p128", "student/p32",
              "teacher/cls", "teacher/p512", "teacher/p128", "teacher/p32"]
    objects = []
    for b, slot in enumerate(["key", "computer", "cup"][:n_obj]):
        xyz = rng.normal(size=(n_pts, 3))
        w = {k: (rng.uniform(size=n_pts) ** 4).round(3).tolist() for k in ("uni3d_g", "daer_dap", "daer_cls")}
        for v in w.values():
            v[0] = 1.0
        shares = rng.dirichlet(np.ones(len(groups)))
        objects.append({"slot": slot, "lvis_class": slot, "cid": b, "test_index": b, "model_id": f"obj{b}",
                        "n_points_model": 10000, "xyz": xyz.round(3).tolist(),
                        "rgb": rng.uniform(size=(n_pts, 3)).round(3).tolist(), "w": w,
                        "w_scale": {k: {"point_max": 1.0, "patch_max": 1.0, "patch_sum": 1.0,
                                        "patch_entropy_nats": 1.0} for k in w},
                        "uni3d_cls_self_attn": 0.5,
                        "dap_shares": {g: round(float(s), 4) for g, s in zip(groups, shares)}})
    return {"item": "attention maps", "models": {}, "checks": {}, "objects": objects}


def test_make_attention_maps_renders(tmp_path):
    pytest.importorskip("matplotlib")
    res = tmp_path / "attention_maps.json"
    res.write_text(json.dumps(attention_json()))
    subprocess.run([sys.executable, str(ROOT / "paper" / "make_attention_maps.py"), "--results", str(res),
                    "--outdir", str(tmp_path / "out")], check=True)
    for ext in ("png", "pdf"):
        f = tmp_path / "out" / f"attention_maps.{ext}"
        assert f.exists() and f.stat().st_size > 1000
