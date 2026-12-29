"""MCTS attention policy: tree search over edits of the DAP calibration ``C``.

State: the calibration ``C`` (``n_queries x n_groups``) added to the between-group attention logits of
:class:`daer.models.dap.DAPPool`; the root is the current calibration (``C = 0`` is ``A_initial``). Actions: the
no-op plus

* ``structured``: ``+-Delta`` along fixed group contrasts shared by every query (:func:`group_contrasts`); or
* ``random``: ``+-Delta`` on a random mask covering ``mask_frac`` of the (query, group) cells.

Every entry of ``C`` is clipped to ``[-max_abs, max_abs]``.

Search (:func:`search`, ``budget`` simulations): selection by UCT, child score
``Q_norm + c_uct * sqrt(2 ln N_parent / (n + eps))`` with the values min-max normalised over the tree (or
epsilon-greedy selection: a random child with probability ``epsilon``, else the highest value), expansion of every
action of a visited leaf up to ``max_depth``, a random roll-out of ``rollout_depth`` actions whose last state is
scored by the reward, and incremental-mean back-up along the path. The most visited root action is returned.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch


@dataclass
class AttnMCTSConfig:
    budget: int = 100
    c_uct: float = 1.5
    eps: float = 1e-6
    rollout_depth: int = 5
    max_depth: int = 3
    actions: str = "structured"  # structured | random
    n_masks: int = 8            # random: masks per expanded node; each is tried with +Delta and -Delta
    mask_frac: float = 0.1      # random: share of the (query, group) cells in a mask
    delta: float = 0.3
    max_abs: float = 8.0        # |C| is clipped to this value
    selection: str = "uct"      # uct | egreedy
    epsilon: float = 0.1        # egreedy: probability of a random child


class _Node:
    __slots__ = ("state", "depth", "children", "actions", "n", "w")

    def __init__(self, state: torch.Tensor, depth: int):
        self.state = state
        self.depth = depth
        self.children: Optional[List["_Node"]] = None
        self.actions: Optional[List[torch.Tensor]] = None
        self.n = 0
        self.w = 0.0

    @property
    def q(self) -> float:
        return self.w / self.n if self.n else 0.0


def group_contrasts(group_names: Sequence[str]) -> Dict[str, torch.Tensor]:
    """Fixed +-1/2 contrasts over the DAP groups (names ``<source>/<cls|pN>``): frozen vs fine-tuned tower, CLS vs
    local groups, frozen CLS vs fine-tuned CLS, frozen local vs fine-tuned local, finest vs coarsest level. Only
    contrasts with both sides present are returned; a positive step moves attention mass from the second-named side
    to the first."""
    src = [n.split("/")[0] for n in group_names]
    kind = [n.split("/")[1] for n in group_names]
    is_cls = np.array([k == "cls" for k in kind])
    res = np.array([int(k[1:]) if k != "cls" else 0 for k in kind])
    local_res = sorted({r for r in res if r > 0})
    is_t = np.array([s == "teacher" for s in src])
    sides = {
        "teacher_vs_student": (is_t, ~is_t),
        "cls_vs_local": (is_cls, ~is_cls),
        "teacher_cls_vs_student_cls": (is_t & is_cls, ~is_t & is_cls),
        "teacher_local_vs_student_local": (is_t & ~is_cls, ~is_t & ~is_cls),
    }
    if len(local_res) >= 2:
        sides["fine_vs_coarse"] = (res == local_res[-1], res == local_res[0])
    out = {}
    for name, (a, b) in sides.items():
        if a.any() and b.any():
            out[name] = torch.from_numpy(0.5 * a.astype(np.float32) - 0.5 * b.astype(np.float32))
    return out


class ActionSpace:
    """Action sets of the tree nodes and the random roll-out policy."""

    def __init__(self, shape, cfg: AttnMCTSConfig, group_names: Optional[Sequence[str]] = None):
        self.shape, self.cfg = tuple(shape), cfg
        if cfg.actions == "structured":
            con = group_contrasts(group_names or [])
            if not con:
                raise ValueError("structured DAP actions need at least one group contrast")
            self.names = list(con)
            nq = self.shape[0]
            self.fixed = [cfg.delta * s * v.expand(nq, -1).clone() for v in con.values() for s in (1.0, -1.0)]
        elif cfg.actions == "random":
            self.fixed = None
        else:
            raise KeyError(f"unknown DAP action space {cfg.actions!r}")

    def _random_mask(self, rng: np.random.Generator, sign: float) -> torch.Tensor:
        n = int(np.prod(self.shape))
        k = max(1, int(round(self.cfg.mask_frac * n)))
        a = np.zeros(n, np.float32)
        a[rng.choice(n, k, replace=False)] = sign * self.cfg.delta
        return torch.from_numpy(a.reshape(self.shape))

    def node_actions(self, rng: np.random.Generator) -> List[torch.Tensor]:
        """The no-op first, then the edits."""
        if self.fixed is not None:
            return [torch.zeros(self.shape)] + self.fixed
        acts = [torch.zeros(self.shape)]
        for _ in range(self.cfg.n_masks):
            a = self._random_mask(rng, 1.0)
            acts += [a, -a]
        return acts

    def rollout_action(self, rng: np.random.Generator) -> torch.Tensor:
        if self.fixed is not None:
            return self.fixed[int(rng.integers(len(self.fixed)))]
        return self._random_mask(rng, 1.0 if rng.random() < 0.5 else -1.0)


def search(root_state: torch.Tensor, reward_fn: Callable[[torch.Tensor], float], space: ActionSpace,
           rng: np.random.Generator) -> Dict[str, object]:
    """One MCTS instance from ``root_state`` (CPU tensor); ``reward_fn(state)`` is the hybrid reward of a calibration
    relative to the root (rewards of identical states are cached). Returns the most visited root ``action``, its
    ``index`` (0 = no-op), the root children's ``visits`` and values ``q``, and ``n_evals``."""
    cfg = space.cfg
    clip = lambda s: s.clamp(-cfg.max_abs, cfg.max_abs)  # noqa: E731
    root = _Node(root_state.clone(), 0)
    lo, hi = math.inf, -math.inf
    cache: Dict[bytes, float] = {}

    def evaluate(s: torch.Tensor) -> float:
        key = s.numpy().round(4).tobytes()
        if key not in cache:
            cache[key] = float(reward_fn(s))
        return cache[key]

    def norm_q(node: _Node) -> float:
        return 0.0 if hi <= lo else (node.q - lo) / (hi - lo)

    for _ in range(cfg.budget):
        node, path = root, [root]
        # selection: descend through expanded nodes; an unvisited child ends the descent
        while node.children is not None and node.depth < cfg.max_depth:
            ln_n = math.log(max(node.n, 1))
            if cfg.selection == "egreedy":
                node = (node.children[int(rng.integers(len(node.children)))] if rng.random() < cfg.epsilon
                        else max(node.children, key=lambda ch: ch.q))
            else:
                node = max(node.children, key=lambda ch: norm_q(ch) + cfg.c_uct * math.sqrt(2 * ln_n / (ch.n + cfg.eps)))
            path.append(node)
            if node.n == 0:
                break
        # expansion of a visited, non-terminal leaf
        if node.n > 0 and node.children is None and node.depth < cfg.max_depth:
            node.actions = space.node_actions(rng)
            node.children = [_Node(clip(node.state + a), node.depth + 1) for a in node.actions]
            node = node.children[int(rng.integers(len(node.children)))]
            path.append(node)
        # simulation: random roll-out, value = reward of its last state
        s = node.state
        for _ in range(cfg.rollout_depth):
            s = clip(s + space.rollout_action(rng))
        r = evaluate(s)
        # back-up (incremental mean)
        for p in path:
            p.n += 1
            p.w += r
            lo, hi = min(lo, p.q), max(hi, p.q)

    if root.children is None:
        return {"action": torch.zeros(root_state.shape), "index": 0, "visits": [], "q": [], "n_evals": len(cache)}
    visits = [c.n for c in root.children]
    qs = [c.q for c in root.children]
    top = max(range(len(visits)), key=lambda i: (visits[i], qs[i]))
    return {"action": root.actions[top], "index": top, "visits": visits, "q": qs, "n_evals": len(cache)}
