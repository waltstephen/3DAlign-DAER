"""Dynamic attention pooling (daer.models.dap) and its wiring in DAER: phase 1b / phase 2 training steps with the MCTS
attention policy, the w/o-MCTS and mean-fusion ablation switches."""
import pytorch_lightning as pl
import torch
import torch.nn.functional as F

from daer.config import build_datamodule, build_module
from daer.models.dap import DAPConfig, DAPPool, category_score, group_layout, mean_average_precision


def _pool(nq=4, sizes=(1, 6, 3)):
    names = ["student/cls", "student/p6", "teacher/cls"][: len(sizes)]
    return DAPPool(DAPConfig(n_queries=nq, key_dim=8), dim=16, group_names=names, group_sizes=sizes)


def test_equal_gate_init_and_calibration_shift():
    torch.manual_seed(0)
    pool = _pool()
    groups = [torch.randn(5, s, 16) for s in pool.group_sizes]
    out = pool(groups)
    assert torch.allclose(out["mass"], torch.full((3,), 1 / 3), atol=1e-6)     # A_initial: equal mass per group
    assert torch.allclose(out["embed"].norm(dim=-1), torch.ones(5), atol=1e-5)
    U = pool.group_values(groups)
    assert U.shape == (5, 4, 3, 16)
    assert torch.allclose(U[:, :, 0], F.normalize(groups[0][:, 0], dim=-1)[:, None].expand(-1, 4, -1))
    pool.calib[:, 0] = 2.0                                                     # calibration favours group 0
    m2 = pool(groups)["mass"]
    assert m2[0] > 0.7 and torch.isclose(m2.sum(), torch.tensor(1.0))
    assert not torch.allclose(pool(groups)["embed"], out["embed"])
    assert torch.allclose(pool.mix(U, torch.zeros_like(pool.calib))["embed"], out["embed"], atol=1e-6)


def test_frozen_gate_and_cls_init():
    cfg = DAPConfig(n_queries=2, key_dim=8, gate_trainable=False, gate_init="cls")
    pool = DAPPool(cfg, 16, ["student/cls", "student/p6", "teacher/cls", "teacher/p6"], [1, 6, 1, 6])
    assert not pool.gate.requires_grad
    assert torch.allclose(pool.mass(pool.calib).mean(0), torch.tensor([0.45, 0.05, 0.45, 0.05]), atol=1e-6)


def test_mean_fusion_switch():
    pool = DAPPool(DAPConfig(n_queries=2, key_dim=8, within="mean"), 16, ["student/cls", "student/p6"], [1, 6])
    x = [torch.randn(3, 1, 16), torch.randn(3, 6, 16)]
    U = pool.group_values(x)
    assert torch.allclose(U[:, 0, 1], F.normalize(x[1], dim=-1).mean(1), atol=1e-6)
    assert not pool.query.requires_grad and not pool.key.weight.requires_grad
    assert set(pool.state_dict()) == set(_pool(2, (1, 6)).state_dict())        # same state-dict layout


def test_group_layout_sizes():
    names, sizes = group_layout(["student", "teacher"], 512, [[128, 8], [32, 8]])
    assert names[:4] == ["student/cls", "student/p512", "student/p128", "student/p32"]
    assert sizes == [1, 512, 128, 32] * 2


def test_reward_scores():
    P = F.normalize(torch.eye(4) + 0.01, dim=-1)
    T = F.normalize(torch.eye(4), dim=-1)
    y = torch.arange(4)
    assert abs(float(category_score(P, T, y)) - 1.0) < 1e-6
    assert float(category_score(P, T, torch.tensor([1, 0, 3, 2]))) < 0.8
    sim = torch.tensor([[0.9, 0.8, 0.1]])
    rel = torch.tensor([[True, False, True]])
    assert abs(float(mean_average_precision(sim, rel)) - (1 + 2 / 3) / 2) < 1e-6
    torch.manual_seed(0)
    P, T, y = F.normalize(torch.randn(12, 8), dim=-1), F.normalize(torch.randn(3, 8), dim=-1), torch.arange(12) % 3
    parts = [float(category_score(P, T, y, metric=m)) for m in ("r1", "r5", "map")]   # external-metric switch
    assert abs(float(category_score(P, T, y)) - sum(parts) / 3) < 1e-6 and parts[1] == 1.0


def _fit(cfg, steps):
    module = build_module(cfg)
    trainer = pl.Trainer(max_steps=steps, accelerator="cpu", devices=1, enable_progress_bar=False,
                         enable_checkpointing=False, logger=False, limit_val_batches=0)
    trainer.fit(module, datamodule=build_datamodule(cfg))
    return module


def test_daer_phase2_step_with_policy(small_config, monkeypatch):
    import daer.mcts.attention as attention

    real, chosen = attention.search, []

    def search_first_edit(root, reward, space, rng):   # real search, then commit the first contrast edit
        res = real(root, reward, space, rng)
        chosen.append(space.fixed[0])
        return {**res, "index": 1, "action": space.fixed[0]}

    monkeypatch.setattr(attention, "search", search_first_edit)
    cfg = small_config(dap={"mcts_start_step": 1, "gate_trainable": False, "accept_positive": False})
    module = _fit(cfg, 3)
    assert len(chosen) == 2 and torch.allclose(module.dap_pool.calib, 2 * chosen[0])   # two searches, two edits
    keys = module.trainable_state_keys()
    assert "dap_pool.calib" in keys and "dap_pool.gate" in keys
    assert not any(k.startswith("point_encoder.teacher") for k in keys)
    assert module._dap_last_search == 2                                       # searches at steps 1 and 2
    rs = module._dap_rs[0]
    assert rs["name"] == "shapenet_cat" and rs["step"] == 2
    assert rs["groups"][0].shape == (9, 1, 64) and rs["groups"][1].shape == (9, 32, 64)   # student CLS / patches
    assert module.dap_pool.calib.abs().sum() > 0                               # an edit of C was applied
    assert not module.dap_pool.gate.requires_grad
    module.eval()
    pts = torch.rand(2, 512, 6)
    with torch.no_grad():
        out = module.encode_points(pts, levels=False)
        e_init = module.dap_pool.mix(out["dap_U"], torch.zeros_like(module.dap_pool.calib))["embed"]
    assert out["global"].shape == (2, 64) and torch.allclose(out["global"].norm(dim=-1), torch.ones(2), atol=1e-5)
    assert not torch.allclose(out["global"], e_init)


def test_daer_phase1b_and_wo_mcts_keep_initial_attention(small_config):
    module = _fit(small_config(dap={"gate_trainable": True}), 2)               # policy off (default start step)
    assert module.dap_pool.calib.abs().sum() == 0 and module._dap_rs is None
    assert module.dap_pool.gate.requires_grad
    opt = module.configure_optimizers()["optimizer"]
    assert opt.param_groups[-1]["initial_lr"] == module.dap_cfg.gate_lr                 # gate group
