"""Zero-shot classification protocol of Uni3D (Objaverse-LVIS, ModelNet40, ScanObjectNN).

Class names: Uni3D ``labels.json`` (key per set in :data:`LABEL_KEYS`); prompts: Uni3D ``templates.json``
``modelnet40_64`` (the default prompt set of Uni3D's evaluation), ensembled per class
(:func:`daer.eval.common.class_text_embeddings`); score = cosine between the 3D embedding and the class embeddings;
accuracy = instance-level top-1 / 3 / 5 (%).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import torch

from daer.paths import REPO

META_DIR = REPO / "configs" / "uni3d_meta"
PROMPT = "modelnet40_64"
LABEL_KEYS = {"lvis": "objaverse_lvis_openshape", "mn40": "modelnet40_openshape", "sonn": "scanobjnn_openshape"}


def class_names_and_templates(name: str, meta_dir=META_DIR, prompt: str = PROMPT) -> Tuple[List[str], List[str]]:
    labels = json.load(open(Path(meta_dir) / "labels.json"))[LABEL_KEYS[name]]
    templates = json.load(open(Path(meta_dir) / "templates.json"))[prompt]
    return labels, templates


def topk_acc(logits: torch.Tensor, target: torch.Tensor, ks=(1, 3, 5)) -> dict:
    top = logits.topk(max(ks), dim=-1).indices
    hit = top == target[:, None]
    return {f"top{k}": float(hit[:, :k].any(-1).float().mean() * 100) for k in ks}
