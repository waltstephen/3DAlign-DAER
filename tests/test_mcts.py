"""MCTS attention policy (daer.mcts.attention): action spaces and tree search over the DAP calibration C."""
import numpy as np
import torch

from daer.mcts.attention import ActionSpace, AttnMCTSConfig, group_contrasts, search
from daer.models.dap import group_layout

NAMES = ["student/cls", "student/p8", "teacher/cls", "teacher/p8"]
TEACHER = torch.tensor([0.0, 0.0, 1.0, 1.0])


def test_structured_contrasts():
    names, _ = group_layout(["student", "teacher"], 512, [[128, 8], [32, 8]])
    con = group_contrasts(names)
    assert set(con) == {"teacher_vs_student", "cls_vs_local", "teacher_cls_vs_student_cls",
                        "teacher_local_vs_student_local", "fine_vs_coarse"}
    assert con["teacher_vs_student"].tolist() == [-0.5] * 4 + [0.5] * 4
    assert con["fine_vs_coarse"].tolist() == [0, 0.5, 0, -0.5] * 2
    assert set(group_contrasts(names[:4])) == {"cls_vs_local", "fine_vs_coarse"}   # one source only


def test_random_node_actions_masks():
    cfg = AttnMCTSConfig(actions="random", n_masks=3, mask_frac=0.1, delta=0.3)
    acts = ActionSpace((8, 8), cfg).node_actions(np.random.default_rng(0))
    assert len(acts) == 7 and acts[0].abs().sum() == 0
    for a in acts[1:]:
        assert int((a != 0).sum()) == 6 and torch.allclose(a.abs().max(), torch.tensor(0.3))


def test_mcts_moves_towards_reward_optimum():
    cfg = AttnMCTSConfig(budget=60, rollout_depth=0, max_depth=2, actions="random", n_masks=6, mask_frac=0.25,
                         delta=0.5)
    space = ActionSpace((2, 2), cfg)
    target = torch.tensor([[2.0, -1.0], [0.0, 1.0]])
    state = torch.zeros(2, 2)
    rng = np.random.default_rng(0)
    d0 = (state - target).pow(2).sum()
    for _ in range(12):
        base = -(state - target).pow(2).sum()
        res = search(state, lambda s: float(-(s - target).pow(2).sum() - base), space, rng)
        state = state + res["action"]
        assert sum(res["visits"]) == cfg.budget - 1                         # first simulation evaluates the root
    assert (state - target).pow(2).sum() < 0.3 * d0


def test_structured_mcts_finds_teacher_direction():
    cfg = AttnMCTSConfig(budget=100, rollout_depth=5, max_depth=3, delta=0.3)
    space = ActionSpace((3, 4), cfg, NAMES)
    assert len(space.node_actions(np.random.default_rng(0))) == 1 + 2 * 4
    rew = lambda s: float((s * TEACHER).mean(0).sum() - 0.05 * s.pow(2).sum())   # noqa: E731
    res = search(torch.zeros(3, 4), rew, space, np.random.default_rng(0))
    a = res["action"]
    assert (a[:, 2:].sum() - a[:, :2].sum()) > 0 and torch.allclose(a[0], a[1])  # shared by every query
    assert res["n_evals"] <= cfg.budget


def test_mcts_noop_when_every_edit_hurts():
    cfg = AttnMCTSConfig(budget=40, rollout_depth=0, max_depth=1, actions="random", n_masks=4)
    res = search(torch.zeros(3, 2), lambda s: float(-s.abs().sum()), ActionSpace((3, 2), cfg), np.random.default_rng(1))
    assert res["index"] == 0 and res["action"].abs().sum() == 0


def test_egreedy_selection_finds_improving_edit():
    cfg = AttnMCTSConfig(budget=60, rollout_depth=0, max_depth=2, selection="egreedy", epsilon=0.1)
    res = search(torch.zeros(2, 4), lambda s: float((s * TEACHER).mean(0).sum()), ActionSpace((2, 4), cfg, NAMES),
                 np.random.default_rng(0))
    assert (res["action"][:, 2:].sum() - res["action"][:, :2].sum()) > 0


def test_calibration_is_clipped():
    cfg = AttnMCTSConfig(budget=30, rollout_depth=3, max_depth=3, delta=0.3, max_abs=0.3)
    seen = []

    def rew(s):
        seen.append(float(s.abs().max()))
        return float((s * TEACHER).sum())

    search(torch.zeros(1, 4), rew, ActionSpace((1, 4), cfg, NAMES), np.random.default_rng(0))
    assert max(seen) <= 0.3 + 1e-6
