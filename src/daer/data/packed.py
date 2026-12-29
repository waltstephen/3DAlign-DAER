"""Packed text-3D pair corpus.

Layout (written by ``scripts/pack_corpus.py`` and ``scripts/build_splits.py``)::

    <root>/shards/<shard>.xyz.npy    float16 (n, P, 3)   object coordinates
    <root>/shards/<shard>.rgb.npy    uint8   (n, P, 3)   colour in [0, 255]
    <root>/shards/<shard>.ids.txt    one object id per row
    <root>/shards/<shard>.valid.npy  bool (n,)           True for objects with a readable, finite cloud
    <root>/<split>.npz               shard (int16), row (int32), label (int32), cap_off (int64, n + 1), shard_names
    <root>/<split>.captions.bin      utf-8 captions, row i = bytes[cap_off[i]:cap_off[i + 1]]
    <root>/axis_map.json             optional {shard-name prefix: 3x3 matrix}, applied as ``xyz @ M`` on read

Captions live in one byte buffer and points in memory maps, so DataLoader workers do not duplicate millions of
Python objects.

Per-sample processing follows Uni3D: ``n_points`` random points of the stored cloud, centre + unit-sphere
normalisation and, for training, random scale (0.8-1.25), shift (+-0.1), small rotation perturbation, full rotation
about the up (y) axis and "RGB drop" (colour replaced by the constant 0.4 with probability ``rgb_drop_prob``).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class PairSample:
    points: torch.Tensor        # (N, 6) xyz + rgb
    text: str
    label: int = -1             # split-specific integer (e.g. query index of a retrieval split; -1 if unused)
    meta: Dict[str, Any] = field(default_factory=dict)


def collate_pairs(batch: List[PairSample]) -> Dict[str, Any]:
    return {
        "points": torch.stack([b.points for b in batch]),
        "text": [b.text for b in batch],
        "label": torch.tensor([b.label for b in batch], dtype=torch.long),
        "meta": [b.meta for b in batch],
    }


def pc_norm(xyz: np.ndarray) -> np.ndarray:
    xyz = xyz - xyz.mean(axis=0, keepdims=True)
    m = np.sqrt((xyz ** 2).sum(axis=1)).max()
    return xyz / max(m, 1e-6)


def uni3d_augment(xyz: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    xyz = xyz * rng.uniform(0.8, 1.25)
    xyz = xyz + rng.uniform(-0.1, 0.1, size=(1, 3))
    a = np.clip(0.06 * rng.standard_normal(3), -0.18, 0.18)
    Rx = np.array([[1, 0, 0], [0, np.cos(a[0]), -np.sin(a[0])], [0, np.sin(a[0]), np.cos(a[0])]])
    Ry = np.array([[np.cos(a[1]), 0, np.sin(a[1])], [0, 1, 0], [-np.sin(a[1]), 0, np.cos(a[1])]])
    Rz = np.array([[np.cos(a[2]), -np.sin(a[2]), 0], [np.sin(a[2]), np.cos(a[2]), 0], [0, 0, 1]])
    xyz = xyz @ (Rz @ Ry @ Rx)
    t = rng.uniform() * 2 * np.pi
    c, s = np.cos(t), np.sin(t)
    return xyz @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


class PackedPointText(Dataset):
    def __init__(
        self,
        root: str | Path,
        split: str,
        *,
        n_points: int = 10000,
        augment: bool = False,
        rgb_drop_prob: float = 0.0,
        seed: int = 0,
        limit: Optional[int] = None,
    ):
        self.root = Path(root)
        idx = np.load(self.root / f"{split}.npz", allow_pickle=False)
        self.shard = idx["shard"]
        self.row = idx["row"]
        self.label = idx["label"] if "label" in idx else np.full(len(self.row), -1, np.int32)
        self.cap_off = idx["cap_off"]
        self.shard_names = [str(s) for s in idx["shard_names"]]
        self.captions = np.fromfile(self.root / f"{split}.captions.bin", dtype=np.uint8)
        self.n = len(self.row) if limit is None else min(limit, len(self.row))
        self.n_points = n_points
        self.augment = augment
        self.rgb_drop_prob = rgb_drop_prob
        self.seed = seed
        self._mm: Dict[int, tuple] = {}
        self._rng: Optional[np.random.Generator] = None
        amap = {}
        if (self.root / "axis_map.json").exists():
            amap = json.loads((self.root / "axis_map.json").read_text())
        self._axis = [np.asarray(amap[n.split("_")[0]], np.float32) if n.split("_")[0] in amap else None
                      for n in self.shard_names]

    def __len__(self) -> int:
        return self.n

    def _arrays(self, s: int):
        if s not in self._mm:
            base = self.root / "shards" / self.shard_names[s]
            self._mm[s] = (np.load(f"{base}.xyz.npy", mmap_mode="r"), np.load(f"{base}.rgb.npy", mmap_mode="r"))
        return self._mm[s]

    def caption(self, i: int) -> str:
        return bytes(self.captions[self.cap_off[i]: self.cap_off[i + 1]]).decode("utf-8")

    def points(self, i: int, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        """(n_points, 6) xyz + rgb in [0, 1]; without ``rng`` the point subset is fixed per row (seeded by ``i``)
        and no augmentation is applied."""
        xyz_mm, rgb_mm = self._arrays(int(self.shard[i]))
        r = int(self.row[i])
        xyz = np.asarray(xyz_mm[r], dtype=np.float32)
        rgb = np.asarray(rgb_mm[r], dtype=np.float32) / 255.0
        M = self._axis[int(self.shard[i])]
        if M is not None:
            xyz = xyz @ M
        P = xyz.shape[0]
        if self.n_points < P:
            sel = (rng or np.random.default_rng(i)).choice(P, self.n_points, replace=False)
            xyz, rgb = xyz[sel], rgb[sel]
        xyz = pc_norm(xyz)
        if self.augment and rng is not None:
            xyz = uni3d_augment(xyz, rng)
        if rng is not None and self.rgb_drop_prob > 0 and rng.uniform() < self.rgb_drop_prob:
            rgb = np.full_like(rgb, 0.4)
        return np.concatenate([xyz, rgb], axis=1).astype(np.float32)

    def _worker_rng(self) -> np.random.Generator:
        if self._rng is None:
            info = torch.utils.data.get_worker_info()
            wid = info.id if info is not None else 0
            self._rng = np.random.default_rng([self.seed, wid, torch.initial_seed() % (2 ** 31)])
        return self._rng

    def __getitem__(self, i: int) -> PairSample:
        rng = self._worker_rng() if self.augment or self.rgb_drop_prob > 0 else None
        return PairSample(points=torch.from_numpy(self.points(i, rng)), text=self.caption(i),
                          label=int(self.label[i]), meta={"idx": i})
