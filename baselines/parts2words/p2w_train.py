#!/usr/bin/env python
"""Run the official Parts2Words ``train.py`` with its per-pair OpenCV EMD loop spread over a fork pool.

    python baselines/parts2words/p2w_train.py --repo <Parts2Words clone> --config <yaml> [--emd-workers 16]

The training loss calls ``emd_inference_opencv_test(cost, w1, w2)`` once per batch (B x B pairs, one ``cv2.EMD``
each). The replacement computes the same ``cv2.EMD(w1, w2, DIST_USER, cost)`` per pair (same float32 inputs, same
returned cost and flow) in worker processes; the rest of the training code runs as released.
"""
from __future__ import annotations

import argparse
import importlib
import multiprocessing as mp
import os
import sys

import numpy as np
import torch

_POOL = None


def _emd_chunk(args):
    import cv2

    cv2.setNumThreads(1)
    D, W1, W2 = args
    costs, flows = np.empty(len(D), np.float64), np.empty(D.shape, np.float32)
    for i in range(len(D)):
        c, _, f = cv2.EMD(W1[i], W2[i], cv2.DIST_USER, D[i])
        costs[i], flows[i] = c, f
    return costs, flows


def emd_inference_opencv_test_pooled(distance_matrix, weight1, weight2):
    D = distance_matrix.detach().cpu().numpy()
    W1, W2 = weight1.detach().cpu().numpy(), weight2.detach().cpu().numpy()
    step = max(1, -(-len(D) // (4 * _POOL._processes)))
    parts = _POOL.map(_emd_chunk, [(D[a:a + step], W1[a:a + step], W2[a:a + step]) for a in range(0, len(D), step)])
    costs = np.concatenate([p[0] for p in parts])
    flows = np.concatenate([p[1] for p in parts])
    return torch.Tensor(costs.tolist()).cuda(), torch.from_numpy(flows).cuda()


def main() -> int:
    global _POOL
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--emd-workers", type=int, default=16)
    args = ap.parse_args()
    _POOL = mp.get_context("fork").Pool(args.emd_workers)     # before any CUDA initialisation
    os.chdir(args.repo)
    sys.path.insert(0, args.repo)
    sys.argv = [sys.argv[0], "--config", args.config]
    import train  # the official script: parses --config, builds the modules, set_seed()

    importlib.import_module(train.cfg.models).emd_inference_opencv_test = emd_inference_opencv_test_pooled
    train.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
