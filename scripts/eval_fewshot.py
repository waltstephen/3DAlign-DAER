#!/usr/bin/env python
"""Few-shot linear probe on frozen Objaverse-LVIS embeddings, fixed query set (daer.eval.fewshot).

    python scripts/eval_fewshot.py --emb EMB/lvis.npy --labels OUT/lvis.labels.npy --out fewshot.json \
        [--shots 1 2 4 8 16] [--seeds 10]

Inputs: the embeddings / labels written by scripts/eval_zeroshot.py (``--emb-dir`` / ``--out-dir``). Output JSON:
``{"protocol": "fixedq", "emb", "labels", "seeds", "shots", "results": {"<k>-shot": {"mean", "std", "runs" (top-1 %
per seed), "wd", "n_classes", "n_train_last", "n_test_last"}}}``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import torch

from daer.eval.fewshot import SHOTS, fixedq_probe


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True, help="(N, D) embeddings .npy")
    ap.add_argument("--labels", required=True, help="(N,) class ids .npy")
    ap.add_argument("--shots", type=int, nargs="+", default=list(SHOTS))
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.from_numpy(np.load(args.emb).astype(np.float32))
    y = np.load(args.labels).astype(np.int64)
    assert len(x) == len(y), (x.shape, y.shape)
    res = fixedq_probe(x, y, args.shots, args.seeds, dev)
    print("fixedq", " ".join(f"{k}:{res[f'{k}-shot']['mean']:.2f}" for k in args.shots), flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"protocol": "fixedq", "emb": args.emb, "labels": args.labels, "seeds": args.seeds,
                               "shots": args.shots, "results": res}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
