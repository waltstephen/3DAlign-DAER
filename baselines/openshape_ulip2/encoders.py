"""OpenShape-PointBERT / OpenShape-SparseConv and ULIP-2 built from their official code (cloned repository passed as
``repo``) and the checkpoints published by their authors, behind one interface:

* ``encode_points(xyz, feat)``: xyz (B, N, 3), feat (B, N, 6) = xyz + rgb, in the model's official input convention
  (``ConventionDataset``) -> (B, D) embeddings;
* ``OpenCLIPText``: the text tower of all three models, OpenCLIP ViT-bigG-14 (laion2b_s39b_b160k).

Official input conventions (from the official evaluation loaders):

* OpenShape (``src/data.py`` ModelNet40Test / ObjaverseLVIS / ScanObjectNNTest, ``configs/train.yaml``): y_up ->
  swap y and z, then centre + unit sphere; 10,000 points (ScanObjectNN: resampled with replacement from 2,048).
* ULIP-2 (``data/dataset_3d.py``): no axis swap, ``pc_norm``, rgb from file (Objaverse-LVIS), constant 0.4
  (ModelNet40); ScanObjectNN as read by ``daer.data.uni3d_eval``.
"""
from __future__ import annotations

import importlib
import re
import sys
import types
from collections import OrderedDict
from types import SimpleNamespace
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from daer.data.packed import pc_norm

OPENCLIP_BIGG = "ViT-bigG-14"


class OpenCLIPText(nn.Module):
    """Text tower of an OpenCLIP model loaded from a local checkpoint file (the vision tower is dropped)."""

    def __init__(self, name: str, weights: str):
        super().__init__()
        import open_clip

        model = open_clip.create_model(name, pretrained=weights)
        model.visual = nn.Identity()  # encode_text never uses it
        self.model = model.eval()
        self.tokenizer = open_clip.get_tokenizer(name)

    @torch.no_grad()
    def forward(self, texts: List[str]) -> torch.Tensor:
        dev = next(self.model.parameters()).device
        return self.model.encode_text(self.tokenizer(texts).to(dev)).float()


def _strip_module(state: dict) -> "OrderedDict[str, torch.Tensor]":
    # OpenShape example.py: keep the DDP keys and drop the "module." prefix
    pat = re.compile("module.")
    return OrderedDict((re.sub(pat, "", k), v) for k, v in state.items() if re.search("module", k))


class OpenShapeModel(nn.Module):
    """OpenShape checkpoint (HF ``OpenShape/openshape-*``), official ``src/models`` code. The farthest-point
    sampler of its PointBERT grouping is ``dgl.geometry.farthest_point_sampler``."""

    def __init__(self, kind: str, repo: str, ckpt: str):
        super().__init__()
        from omegaconf import OmegaConf

        cfg = OmegaConf.load(f"{repo}/src/configs/train.yaml")
        self.kind = kind
        if kind == "pointbert":
            # README: pointbert_all = model.name=PointBERT model.scaling=4 model.use_dense=True
            cfg.model.name, cfg.model.scaling, cfg.model.use_dense = "PointBERT", 4, True
            # the ppat module alone (src/models/__init__.py also imports MinkowskiEngine)
            pkg = types.ModuleType("openshape_models")
            pkg.__path__ = [f"{repo}/src/models"]
            sys.modules.setdefault("openshape_models", pkg)
            self.net = importlib.import_module("openshape_models.ppat").make(cfg)
            self.net = torch.nn.SyncBatchNorm.convert_sync_batchnorm(self.net)  # as example.py (same keys)
        elif kind == "spconv":
            # Minkowski_resnet.py imports open3d for a file-reading helper the model does not use
            sys.modules.setdefault("open3d", types.ModuleType("open3d"))
            sys.path.insert(0, f"{repo}/src")
            import MinkowskiEngine as ME
            import models as os_models

            self.net = ME.MinkowskiSyncBatchNorm.convert_sync_batchnorm(os_models.make(cfg))
            self.me = ME
        else:
            raise KeyError(kind)
        self.voxel_size = float(cfg.model.voxel_size)
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.net.load_state_dict(_strip_module(sd["state_dict"]), strict=True)
        self.net.eval()

    @torch.no_grad()
    def encode_points(self, xyz: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
        if self.kind == "pointbert":  # use_dense path of train.py: model(xyz_dense, features_dense)
            return self.net(xyz, feat).float()
        # Minkowski path of train.py: batched coordinates + concatenated features, device + voxel size
        coords = self.me.utils.batched_coordinates([p for p in xyz.cpu()], dtype=torch.float32)
        f = feat.cpu().reshape(-1, feat.size(-1))
        return self.net(coords, f, device=xyz.device, quantization_size=self.voxel_size).float()


class ULIP2Model(nn.Module):
    """ULIP-2 PointBERT (10k xyzrgb, OpenCLIP ViT-bigG-14), official ``models/pointbert`` code; the point part of
    ``ULIP2_WITH_OPENCLIP``: ``point_encoder(pc) @ pc_projection``."""

    def __init__(self, repo: str, ckpt: str):
        super().__init__()
        # models/pointbert/dvae.py builds knn_cuda.KNN at import time for the dVAE's DGCNN; the point encoder never
        # calls it
        class _KNN:
            def __init__(self, *a, **k):
                pass

            def __call__(self, *a, **k):
                raise NotImplementedError("knn_cuda is not used by the ULIP-2 point encoder")

        sys.modules.setdefault("knn_cuda", types.SimpleNamespace(KNN=_KNN))
        sys.path.insert(0, repo)
        from models.pointbert.point_encoder import PointTransformer_Colored
        from utils.config import cfg_from_yaml_file

        cfg = cfg_from_yaml_file(f"{repo}/models/pointbert/ULIP_2_PointBERT_10k_colored_pointclouds.yaml")
        self.point_encoder = PointTransformer_Colored(cfg.model, args=SimpleNamespace(evaluate_3d=True))
        self.pc_projection = nn.Parameter(torch.empty(768, 1280))
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
        mine = {k: v for k, v in sd.items() if k.startswith("point_encoder.") or k == "pc_projection"}
        self.load_state_dict(mine, strict=True)  # every point-side tensor comes from the checkpoint
        self.eval()

    @torch.no_grad()
    def encode_points(self, xyz: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
        return (self.point_encoder(feat.contiguous()) @ self.pc_projection).float()


def build_baseline(kind: str, repo: str, ckpt: str) -> nn.Module:
    if kind in ("openshape_pointbert", "openshape_sparseconv"):
        return OpenShapeModel({"openshape_pointbert": "pointbert", "openshape_sparseconv": "spconv"}[kind], repo, ckpt)
    if kind == "ulip2":
        return ULIP2Model(repo, ckpt)
    raise KeyError(kind)


class ConventionDataset(Dataset):
    """A ``daer.data.uni3d_eval`` test set (centred unit-sphere xyz + rgb) in a model's official input convention.
    ``swap_yz``: OpenShape y-up (normalisation commutes with the swap); ``resample``: draw that many points with
    replacement and renormalise (normalisation is translation / scale invariant, so this equals normalising the raw
    resampled cloud); ``rgb``: constant colour. Sampling is seeded per item."""

    def __init__(self, base: Dataset, swap_yz: bool = False, resample: Optional[int] = None,
                 rgb: Optional[float] = None, seed: int = 0):
        self.base, self.swap_yz, self.resample, self.rgb, self.seed = base, swap_yz, resample, rgb, seed

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, i: int):
        pts, label, name = self.base[i]
        pts = pts.numpy().copy()
        if self.resample and pts.shape[0] != self.resample:
            idx = np.random.default_rng(self.seed * 1_000_003 + i).choice(pts.shape[0], self.resample)
            pts = pts[idx]
            pts[:, :3] = pc_norm(pts[:, :3])
        if self.swap_yz:
            pts[:, [1, 2]] = pts[:, [2, 1]]
        if self.rgb is not None:
            pts[:, 3:6] = self.rgb
        return torch.from_numpy(pts.astype(np.float32)), label, name


# official input convention per model and test set (None: the test set as read)
CONVENTIONS = {
    "openshape_pointbert": {"lvis": dict(swap_yz=True), "mn40": dict(swap_yz=True),
                            "sonn": dict(swap_yz=True, resample=10000)},
    "ulip2": {"lvis": None, "mn40": dict(rgb=0.4), "sonn": None},
}
CONVENTIONS["openshape_sparseconv"] = CONVENTIONS["openshape_pointbert"]
