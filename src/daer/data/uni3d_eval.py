"""Zero-shot benchmark readers matching Uni3D's evaluation loaders exactly.

Data: ``BAAI/Uni3D`` ``data/test_datasets.zip`` (OpenShape-processed
Objaverse-LVIS, ModelNet40 and ScanObjectNN). Each item is
``(points (N, 6) = xyz + rgb, label, label_name)``; xyz is centred and scaled
to the unit sphere (Uni3D ``pc_norm``, ``openshape_setting=False``), rgb as in
``data/datasets.py`` of the Uni3D repository:

* Objaverse-LVIS: rgb from file (already in [0, 1])
* ModelNet40: ``rgb / 255``
* ScanObjectNN: constant 0.4 (colorless, 2,048 points, OBJ_ONLY)
"""
from __future__ import annotations

import json
import os
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from daer.data.packed import pc_norm

SCANOBJNN_CATS = ["bag", "bin", "box", "cabinet", "chair", "desk", "display", "door", "shelf", "table", "bed",
                  "pillow", "sink", "sofa", "toilet"]


class LVISEval(Dataset):
    def __init__(self, root: str):
        self.root = root
        self.items: List[Tuple[int, str, str, str]] = []
        with open(os.path.join(root, "lvis_testset.txt")) as fh:
            for line in fh:
                p = line.strip().split(",")
                if len(p) >= 4:
                    self.items.append((int(p[0]), p[1], p[2], p[3]))

    def __len__(self) -> int:
        return len(self.items)

    def model_id(self, i: int) -> str:
        return self.items[i][2]

    def targets(self) -> np.ndarray:
        return np.array([it[0] for it in self.items], np.int64)

    def _path(self, rel: str) -> str:
        # Uni3D: PC_PATH_ROOT + path (paths in the txt are relative to the objaverse_lvis dir)
        rel = rel.lstrip("/")
        cand = os.path.join(self.root, rel)
        if os.path.exists(cand):
            return cand
        return os.path.join(os.path.dirname(self.root), rel)

    def __getitem__(self, i: int):
        cid, cname, _, rel = self.items[i]
        d = np.load(self._path(rel), allow_pickle=True).item()
        xyz = pc_norm(d["xyz"].astype(np.float32))
        rgb = d["rgb"].astype(np.float32)
        return torch.from_numpy(np.concatenate([xyz, rgb], 1)), cid, cname


class ModelNet40Eval(Dataset):
    def __init__(self, root: str):
        self.pcs = np.load(os.path.join(root, "test_pc.npy"), allow_pickle=True)
        self.split = json.load(open(os.path.join(root, "test_split.json")))
        names = [l.rstrip() for l in open(os.path.join(root, "modelnet40_shape_names.txt"))]
        self.cate_to_id = {n: i for i, n in enumerate(names)}

    def targets(self) -> np.ndarray:
        return np.array([self.cate_to_id[s["category"]] for s in self.split], np.int64)

    def __len__(self) -> int:
        return len(self.split)

    def __getitem__(self, i: int):
        pc = self.pcs[i]
        xyz = pc_norm(np.array(pc["xyz"], dtype=np.float32))
        rgb = np.array(pc["rgb"], dtype=np.float32) / 255.0
        name = self.split[i]["category"]
        return torch.from_numpy(np.concatenate([xyz, rgb], 1)), self.cate_to_id[name], name


class ScanObjNNEval(Dataset):
    def __init__(self, root: str):
        self.d = np.load(os.path.join(root, "xyz_label.npy"), allow_pickle=True).item()

    def targets(self) -> np.ndarray:
        return np.array(self.d["label"], np.int64).reshape(-1)

    def __len__(self) -> int:
        return len(self.d["xyz"])

    def __getitem__(self, i: int):
        xyz = pc_norm(np.array(self.d["xyz"][i], dtype=np.float32))
        rgb = np.array(self.d["rgb"][i], dtype=np.float32) if "rgb" in self.d else np.full_like(xyz, 0.4)
        lbl = int(self.d["label"][i])
        return torch.from_numpy(np.concatenate([xyz, rgb], 1)), lbl, SCANOBJNN_CATS[lbl]


def build_eval_dataset(name: str, root: str) -> Dataset:
    if name == "lvis":
        return LVISEval(os.path.join(root, "objaverse_lvis"))
    if name == "mn40":
        return ModelNet40Eval(os.path.join(root, "modelnet40"))
    if name == "sonn":
        return ScanObjNNEval(os.path.join(root, "scanobjectnn"))
    raise KeyError(name)


def collate_eval(batch):
    pts = torch.stack([b[0] for b in batch])
    return pts, torch.tensor([b[1] for b in batch]), [b[2] for b in batch]
