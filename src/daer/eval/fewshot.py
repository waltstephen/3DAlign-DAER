"""Few-shot linear probe on frozen Objaverse-LVIS embeddings (fixed query set).

Classes with at least 18 objects take part. Per seed (``numpy.random.default_rng(seed)``, seeds 0 .. n-1) one
permutation is drawn per class (for every class, so a class gets the same permutation for every k); at k shots the
support is the first k objects of the permutation, the next object validates the L2 strength, and the queries are
the objects from position 17 on (the same query set for every k). The probe is a soft-max classifier on the
L2-normalised features, trained with L-BFGS on ``mean CE + wd * |W|^2``, ``wd`` chosen on the validation objects from
:data:`WD_GRID`; logits of inactive classes are masked. Reported: instance top-1 accuracy (%) per seed.
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import torch
import torch.nn.functional as F

WD_GRID = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3]
MIN_OBJECTS = 18          # = 16 support + 1 validation + >= 1 query object
QUERY_START = 17          # queries: permutation positions 17, 18, ...
SHOTS = (1, 2, 4, 8, 16)


def lbfgs_probe(xtr: torch.Tensor, ytr: torch.Tensor, n_cls: int, wd: float, iters: int = 300):
    W = torch.zeros(xtr.size(1), n_cls, device=xtr.device, requires_grad=True)
    b = torch.zeros(n_cls, device=xtr.device, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=iters, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(xtr @ W + b, ytr) + wd * (W ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return W.detach(), b.detach()


def accuracy(logits: torch.Tensor, y: torch.Tensor, active: torch.Tensor) -> float:
    logits = logits.masked_fill(~active, float("-inf"))
    return float((logits.argmax(-1) == y).float().mean() * 100)


def fixedq_probe(x_raw: torch.Tensor, y_np: np.ndarray, shots: Sequence[int] = SHOTS, seeds: int = 10,
                 device: torch.device = torch.device("cpu")) -> Dict[str, dict]:
    """``x_raw`` (N, D) features, ``y_np`` (N,) int64 class ids. Returns ``{"<k>-shot": {"mean", "std", "runs" (one
    accuracy per seed), "wd" (chosen L2 strength per seed), "n_classes", "n_train_last", "n_test_last"}}``."""
    x = F.normalize(x_raw.to(device), dim=-1)
    y = torch.from_numpy(y_np).to(device)
    n_cls = int(y_np.max()) + 1
    by_cls = [np.where(y_np == c)[0] for c in range(n_cls)]
    active = torch.tensor([len(i) >= MIN_OBJECTS for i in by_cls], device=device)
    out = {}
    for k in shots:
        accs, wds = [], []
        for seed in range(seeds):
            rng = np.random.default_rng(seed)
            tr, va, te = [], [], []
            for ids in by_cls:
                pick = rng.permutation(ids)
                if len(ids) < MIN_OBJECTS:
                    continue
                m = min(k, len(ids) - 1)
                tr.extend(pick[:m].tolist())
                if len(ids) - m >= 2:
                    va.append(int(pick[m]))
                te.extend(pick[QUERY_START:].tolist())
            tr, va, te = np.array(sorted(tr)), np.array(sorted(va)), np.array(sorted(te))
            best = None
            for wd in WD_GRID:
                W, b = lbfgs_probe(x[tr], y[tr], n_cls, wd)
                v = accuracy(x[va] @ W + b, y[va], active)
                if best is None or v > best[0]:
                    best = (v, wd, W, b)
            _, wd, W, b = best
            accs.append(accuracy(x[te] @ W + b, y[te], active))
            wds.append(wd)
        out[f"{k}-shot"] = {"mean": float(np.mean(accs)), "std": float(np.std(accs)), "runs": accs, "wd": wds,
                            "n_classes": int(active.sum()), "n_train_last": int(len(tr)), "n_test_last": int(len(te))}
    return out
