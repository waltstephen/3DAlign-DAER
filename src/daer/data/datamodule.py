"""Lightning DataModule over the packed text-3D pair corpus (:mod:`daer.data.packed`)."""
from __future__ import annotations

from typing import Any, Dict, Optional

import pytorch_lightning as pl
from torch.utils.data import DataLoader

from daer.data.packed import PackedPointText, collate_pairs


class PairDataModule(pl.LightningDataModule):
    """``dataset_cfg`` keys: ``root`` (packed corpus), ``n_points``, ``rgb_drop_prob`` (training only), ``seed``,
    ``limit`` ({split: max rows}), ``splits`` ({stage: split file name}, default the stage name)."""

    def __init__(self, dataset_cfg: Dict[str, Any], *, batch_size: int = 64, num_workers: int = 0,
                 use_augment: bool = True):
        super().__init__()
        self.dataset_cfg = dataset_cfg
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.use_augment = use_augment
        self._train: Optional[PackedPointText] = None
        self._val: Optional[PackedPointText] = None

    def _build_split(self, split: str) -> PackedPointText:
        c, train = self.dataset_cfg, split == "train"
        return PackedPointText(
            root=c["root"],
            split=c.get("splits", {}).get(split, split),
            n_points=c.get("n_points", 10000),
            augment=train and self.use_augment,
            rgb_drop_prob=c.get("rgb_drop_prob", 0.5) if train else 0.0,
            seed=c.get("seed", 0),
            limit=c.get("limit", {}).get(split),
        )

    def setup(self, stage: Optional[str] = None) -> None:
        self._train = self._build_split("train")
        self._val = self._build_split("val")

    def _loader(self, ds: PackedPointText, shuffle: bool) -> DataLoader:
        return DataLoader(ds, batch_size=self.batch_size, shuffle=shuffle, num_workers=self.num_workers,
                          collate_fn=collate_pairs, drop_last=shuffle, pin_memory=True,
                          persistent_workers=self.num_workers > 0)

    def train_dataloader(self) -> DataLoader:
        assert self._train is not None
        return self._loader(self._train, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        assert self._val is not None
        return self._loader(self._val, shuffle=False)
