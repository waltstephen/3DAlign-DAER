"""Result files of the baseline drivers, in the layout of the 3DAlign-DAER test outputs.

``$DAER_RESULTS/baselines/<tag>/<benchmark>/``:

* ``zeroshot/zeroshot.json`` ``{"model", ..., "results": {set: {"n", "top1", "top3", "top5"}}}`` +
  ``<set>.top5.npy`` (int32 top-5 classes per object) + ``<set>.labels.npy`` (int32 ground truth);
* ``text2shape/text2shape.json`` ``{"model", ..., "n_shapes", "n_captions", "T2S": {...}, "S2T": {...}}`` +
  ``rankings.npz`` (``t2s`` (n_captions, 10) shape indices, ``s2t`` (n_shapes, 10) caption indices,
  ``caption_shape``) + ``shape_ids.txt``;
* ``fewshot/fewshot.json`` and ``retrieval_1m/retrieval_1m.json`` are written by ``scripts/eval_fewshot.py`` and
  ``scripts/retrieval_1m.py``.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head(repo: str | Path) -> str:
    return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def zeroshot_set(logits: torch.Tensor, target: np.ndarray) -> tuple[dict, np.ndarray]:
    """Instance top-1/3/5 (%) of class logits (N, C) and the per-object top-5 classes."""
    from daer.eval.zeroshot import topk_acc

    t = torch.from_numpy(np.asarray(target, np.int64))
    return {"n": int(len(t)), **topk_acc(logits.float(), t)}, logits.topk(5, dim=-1).indices.numpy().astype(np.int32)


def write_zeroshot(out_dir: str | Path, rows: dict, meta: dict) -> dict:
    """rows: {set: (metrics, top5, labels)} -> ``zeroshot.json`` + per-object files."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, (_, top5, labels) in rows.items():
        np.save(out / f"{name}.top5.npy", np.asarray(top5, np.int32))
        np.save(out / f"{name}.labels.npy", np.asarray(labels, np.int32))
    res = {**meta, "results": {k: v[0] for k, v in rows.items()}}
    (out / "zeroshot.json").write_text(json.dumps(res, indent=1))
    return res


def text2shape_from_scores(sim: np.ndarray | torch.Tensor, caption_shape: np.ndarray, uids: Sequence[str],
                           out_dir: Optional[str | Path] = None, meta: Optional[dict] = None, k: int = 10) -> dict:
    """Text2Shape metrics of a caption x shape score matrix (one joint gallery; caption ``i`` belongs to shape
    ``caption_shape[i]``), with the metric code of ``daer.eval.text2shape``. Writes the result files when
    ``out_dir`` is given."""
    from daer.eval.text2shape import pr_at_k

    sim = torch.as_tensor(np.asarray(sim, np.float32))
    t_lab = np.asarray(caption_shape, np.int64)
    s_lab = np.arange(len(uids), dtype=np.int64)
    assert sim.shape == (len(t_lab), len(s_lab)), (tuple(sim.shape), len(t_lab), len(s_lab))
    res = {**(meta or {}), "n_shapes": len(s_lab), "n_captions": len(t_lab),
           "T2S": {m: float(v) for m, v in pr_at_k(sim, t_lab, s_lab).items()},
           "S2T": {m: float(v) for m, v in pr_at_k(sim.T.contiguous(), s_lab, t_lab).items()}}
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / "rankings.npz", t2s=sim.topk(min(k, sim.shape[1]), dim=1).indices.numpy().astype(np.int32),
                 s2t=sim.T.topk(min(k, sim.shape[0]), dim=1).indices.numpy().astype(np.int32),
                 caption_shape=t_lab.astype(np.int32))
        (out / "shape_ids.txt").write_text("\n".join(uids) + "\n")
        (out / "text2shape.json").write_text(json.dumps(res, indent=1))
    return res


def text2shape_from_embeddings(shapes: np.ndarray, texts: np.ndarray, caption_shape: np.ndarray,
                               uids: Sequence[str], out_dir=None, meta=None) -> dict:
    """Cosine scores of shape / caption embeddings (L2-normalised here) -> ``text2shape_from_scores``."""
    S = torch.nn.functional.normalize(torch.from_numpy(np.asarray(shapes, np.float32)), dim=-1)
    T = torch.nn.functional.normalize(torch.from_numpy(np.asarray(texts, np.float32)), dim=-1)
    return text2shape_from_scores(T @ S.T, caption_shape, uids, out_dir, meta)
