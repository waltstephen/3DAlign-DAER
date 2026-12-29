"""Shared evaluation helpers: build a DAER model and embed point clouds / texts.

Embeddings are computed in fp32 with TF32 matmuls (as Uni3D's evaluation) unless ``amp`` is set. Multi-GPU embedding:
launch with ``torchrun``; each rank embeds a contiguous slice and rank 0 concatenates them.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset, Subset

from daer.config import apply_overrides, build_module, load_yaml


def dist_setup() -> tuple[int, int, torch.device]:
    """(rank, world size, device). Only ``torchrun`` workers form a process group; a plain ``python`` call is
    single-process even when the environment carries cluster-level ``RANK`` / ``WORLD_SIZE`` variables."""
    if "TORCHELASTIC_RUN_ID" in os.environ:
        rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    else:
        rank, world = 0, 1
    if world > 1 and not dist.is_initialized():
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
    if torch.cuda.is_available():
        lr = int(os.environ.get("LOCAL_RANK", 0)) if "TORCHELASTIC_RUN_ID" in os.environ else 0
        torch.cuda.set_device(lr)
        dev = torch.device("cuda", lr)
    else:
        dev = torch.device("cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    return rank, world, dev


def barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def assert_not_dap(obj, who: str) -> None:
    """Guard of code paths that embed with the point tower alone (CLS -> projection). The 3D embedding of a DAP model
    is ``DAER.encode_points`` (DAP pooling over the fine-tuned and frozen token groups); a DAP tower (flag
    ``dap_pooled``), module (``dap_pool``) or checkpoint state dict (``dap_pool.*`` tensors) reaching such a path
    raises instead of returning the CLS embedding."""
    if isinstance(obj, torch.nn.Module):
        dap = getattr(obj, "dap_pool", None) is not None or bool(getattr(obj, "dap_pooled", False))
    else:
        dap = any(str(k).startswith("dap_pool.") for k in obj)
    if dap:
        raise RuntimeError(f"{who}: DAP model / checkpoint on a point-tower-only embedding path; embed it with "
                           "DAER.encode_points (daer.eval.common.embed_points)")


def load_model(config: str, ckpt: Optional[str], overrides: Sequence[str], device: torch.device):
    """DAER model in eval mode on ``device`` and its config. ``ckpt`` None = the towers of the config (Uni3D-g);
    otherwise a trimmed checkpoint (``scripts/export_checkpoint.py``) or a training ``last.ckpt``. A checkpoint with
    ``hyper_parameters.dap`` brings its DAP layout (keys set by the config / overrides take precedence)."""
    cfg = apply_overrides(load_yaml(config), list(overrides))
    ck = torch.load(ckpt, map_location="cpu", weights_only=False) if ckpt else None
    hp_dap = (ck or {}).get("hyper_parameters", {}).get("dap")
    if hp_dap:
        cfg["model"]["dap"] = {**dict(hp_dap), **(cfg["model"].get("dap") or {})}
    module = build_module(cfg)
    if ck is not None:
        module.load_trainable(ck, name=ckpt)
    return module.to(device).eval(), cfg


def _collate_points(batch):
    if isinstance(batch[0], tuple):
        return torch.stack([b[0] for b in batch])
    return torch.stack([b.points for b in batch])


@torch.no_grad()
def embed_points(module, ds: Dataset, device, *, batch_size: int = 64, workers: int = 8,
                 rank: int = 0, world: int = 1, out_prefix: Optional[str] = None,
                 amp: bool = False) -> Optional[np.ndarray]:
    """3D embeddings (``DAER.encode_points``) of every item of ``ds`` (``PairSample`` or ``(points, ...)`` tuples).
    Multi-rank: each rank writes its slice to ``<out_prefix>.part<rank>.npy`` (atomic rename) and rank 0 collects the
    files; other ranks return None."""
    n = len(ds)
    lo, hi = n * rank // world, n * (rank + 1) // world
    part = lambda r: f"{out_prefix}.part{r}.npy"  # noqa: E731
    if world > 1:
        assert out_prefix, "multi-rank embedding needs out_prefix"
        if os.path.exists(part(rank)):        # slice left by an interrupted run
            os.remove(part(rank))
    dl = DataLoader(Subset(ds, range(lo, hi)), batch_size=batch_size, num_workers=workers,
                    collate_fn=_collate_points, pin_memory=True)
    out = []
    for pts in dl:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            e = module.encode_points(pts.to(device, non_blocking=True), levels=False)["global"]
        out.append(e.float().cpu())
    emb = torch.cat(out).numpy() if out else np.zeros((0, module.cfg.embed_dim), np.float32)
    if world == 1:
        return emb
    np.save(f"{out_prefix}.part{rank}.tmp.npy", emb)
    os.replace(f"{out_prefix}.part{rank}.tmp.npy", part(rank))
    if rank != 0:
        return None
    while not all(os.path.exists(part(r)) for r in range(world)):
        time.sleep(10)
    parts = [np.load(part(r)) for r in range(world)]
    for r in range(world):
        os.remove(part(r))
    return np.concatenate(parts)


@torch.no_grad()
def embed_texts(module, texts: List[str], device, *, batch_size: int = 256) -> np.ndarray:
    """L2-normalised text embeddings (n, D) float32."""
    out = []
    for i in range(0, len(texts), batch_size):
        out.append(module.encode_text(texts[i:i + batch_size])["global"].float().cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def class_text_embeddings(module, classnames: List[str], templates: List[str], device) -> np.ndarray:
    """Uni3D zero-shot prompt ensembling: mean of the normalised template embeddings of each class, renormalised."""
    out = []
    for c in classnames:
        e = torch.from_numpy(embed_texts(module, [t.format(c) for t in templates], device))
        e = e / e.norm(dim=-1, keepdim=True)
        e = e.mean(0)
        out.append(e / e.norm())
    return torch.stack(out).numpy()


def save_npy(path: str | Path, arr: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.save(path, arr)
