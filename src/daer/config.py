"""YAML config loading, command-line overrides and model / data construction."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict

import yaml

from daer.data.datamodule import PairDataModule
from daer.models.daer import DAER, DAERConfig
from daer.paths import expand


def _deep_merge(base: Dict[str, Any], over: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_yaml(path: str | Path) -> Dict[str, Any]:
    """Load a YAML config. A top-level ``defaults: other.yaml`` (path relative to this file) is loaded first and
    this file is deep-merged over it; ``${DAER_*}`` path variables are expanded (:mod:`daer.paths`)."""
    path = Path(path)
    with open(path) as fh:
        cfg = yaml.safe_load(fh) or {}
    parent = cfg.pop("defaults", None)
    if parent:
        cfg = _deep_merge(load_yaml(path.parent / parent), cfg)
    return expand(cfg)


def apply_overrides(cfg: Dict[str, Any], overrides: list[str]) -> Dict[str, Any]:
    """``key.sub=value`` overrides; the value is parsed as YAML and numbers stay numbers (``1e-5``, which YAML 1.1
    reads as a string, becomes a float)."""
    cfg = copy.deepcopy(cfg)
    for ov in overrides or []:
        key, val = ov.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        value = yaml.safe_load(val)
        if isinstance(value, str):
            try:
                value = float(value)
            except ValueError:
                pass
        node[parts[-1]] = value
    return cfg


def build_datamodule(cfg: Dict[str, Any]) -> PairDataModule:
    data_cfg = dict(cfg["data"])
    return PairDataModule(
        dataset_cfg=data_cfg["dataset"],
        batch_size=data_cfg.get("batch_size", 64),
        num_workers=data_cfg.get("num_workers", 0),
        use_augment=data_cfg.get("use_augment", True),
    )


def build_module(cfg: Dict[str, Any]) -> DAER:
    return DAER(DAERConfig(**dict(cfg["model"])))
