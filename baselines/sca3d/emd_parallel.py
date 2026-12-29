"""Parallel ``emd_inference_opencv_test`` for SCA3D (same arithmetic as the official per-pair loop).

The official code (``SCA3D/models/model_utils/emd_util.py``) copies, per pair, the (n_region, n_word) cost matrix
and both weight vectors to the CPU and calls ``cv2.EMD(w1, w2, cv2.DIST_USER, cost)``. Here the three tensors are
copied once per call, the pairs are split into contiguous chunks and each chunk is solved by the same ``cv2.EMD``
call on the same float32 arrays in a fork pool (``SCA3D_EMD_PROCS`` workers, default 24; 0/1 = in-process). Costs
are the float64 values cv2 returns, converted to float32 as ``torch.Tensor(distance_list)`` does; flows are stacked
in pair order, so the outputs equal those of the official loop bit for bit.
"""
from __future__ import annotations

import multiprocessing as mp
import os

import cv2
import numpy as np
import torch

_POOL = None
_NPROC = int(os.environ.get("SCA3D_EMD_PROCS", "24"))


def _solve(args):
    cost, w1, w2 = args
    out_c = np.empty(cost.shape[0], np.float64)
    out_f = np.empty(cost.shape, np.float32)
    for i in range(cost.shape[0]):
        c, _, f = cv2.EMD(w1[i], w2[i], cv2.DIST_USER, cost[i])
        out_c[i] = c
        out_f[i] = f
    return out_c, out_f


def _pool():
    global _POOL
    if _POOL is None:
        _POOL = mp.get_context("fork").Pool(_NPROC)
    return _POOL


def emd_inference_opencv_test(distance_matrix, weight1, weight2):
    cost = np.ascontiguousarray(distance_matrix.detach().cpu().numpy())
    w1 = np.ascontiguousarray(weight1.detach().cpu().numpy())
    w2 = np.ascontiguousarray(weight2.detach().cpu().numpy())
    n = cost.shape[0]
    if _NPROC <= 1 or n < 2 * _NPROC:
        c, f = _solve((cost, w1, w2))
    else:
        bounds = np.linspace(0, n, 4 * _NPROC + 1).astype(int)
        parts = _pool().map(_solve, [(cost[a:b], w1[a:b], w2[a:b]) for a, b in zip(bounds[:-1], bounds[1:]) if b > a])
        c = np.concatenate([p[0] for p in parts])
        f = np.concatenate([p[1] for p in parts])
    return torch.from_numpy(c).float().cuda(), torch.from_numpy(f).cuda()
