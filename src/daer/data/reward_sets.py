"""Reward set of the external MCTS reward ``R_ext``: category prompts over 20 training shapes per category.

``shapenet_cat``: the categories are the 55 ShapeNetCore synsets below; a training object belongs to a category when
its object id has the form ``<synset id>_<model id>``. Per category ``per_class`` objects are drawn (one
``numpy.random.default_rng(seed)`` permutation per category, categories in sorted id order, objects in shard order
then training-index order, each object once; categories with fewer than 2 objects are left out). Text2Shape
validation / test shapes are never drawn (ids in ``<root>/t2s_val_ids.txt`` / ``t2s_test_ids.txt``, written by
``scripts/prepare_text2shape.py``). The class texts are the Uni3D ``shapenet_64`` prompt templates filled with the
category names; the reward is category retrieval between these objects and the prompt-ensemble class embeddings
(:func:`daer.models.dap.category_score`).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch

from daer.data.packed import PackedPointText

SHAPENET_SYNSETS = {
    "02691156": "airplane", "02747177": "trash bin", "02773838": "bag", "02801938": "basket", "02808440": "bathtub",
    "02818832": "bed", "02828884": "bench", "02843684": "birdhouse", "02871439": "bookshelf", "02876657": "bottle",
    "02880940": "bowl", "02924116": "bus", "02933112": "cabinet", "02942699": "camera", "02946921": "can",
    "02954340": "cap", "02958343": "car", "02992529": "cellphone", "03001627": "chair", "03046257": "clock",
    "03085013": "keyboard", "03207941": "dishwasher", "03211117": "display", "03261776": "earphone",
    "03325088": "faucet", "03337140": "file cabinet", "03467517": "guitar", "03513137": "helmet", "03593526": "jar",
    "03624134": "knife", "03636649": "lamp", "03642806": "laptop", "03691459": "loudspeaker", "03710193": "mailbox",
    "03759954": "microphone", "03761084": "microwave", "03790512": "motorbike", "03797390": "mug",
    "03928116": "piano", "03938244": "pillow", "03948459": "pistol", "03991062": "flowerpot", "04004475": "printer",
    "04074963": "remote control", "04090263": "rifle", "04099429": "rocket", "04225987": "skateboard",
    "04256520": "sofa", "04330267": "stove", "04379243": "table", "04401088": "telephone", "04460130": "tower",
    "04468005": "train", "04530566": "watercraft", "04554684": "washer",
}


def shapenet_category_set(root: str, meta_dir: str, per_class: int, seed: int = 0) -> Dict[str, object]:
    root_p = Path(root)
    ds = PackedPointText(root, "train")
    skip = set()
    for s in ("val", "test"):
        f = root_p / f"t2s_{s}_ids.txt"
        if f.exists():
            skip |= {l.strip() for l in f.read_text().split("\n") if l.strip()}
    by_syn: Dict[str, List[int]] = {}
    seen = set()
    for si, name in enumerate(ds.shard_names):
        ids = (root_p / "shards" / f"{name}.ids.txt").read_text().split("\n")
        for i in np.nonzero(ds.shard == si)[0]:
            uid = ids[int(ds.row[i])]
            syn = uid.split("_")[0]
            if syn not in SHAPENET_SYNSETS or uid in skip or uid in seen:
                continue
            seen.add(uid)
            by_syn.setdefault(syn, []).append(int(i))
    rng = np.random.default_rng(seed)
    syns = sorted(s for s in by_syn if len(by_syn[s]) >= 2)
    idx, lab = [], []
    for c, s in enumerate(syns):
        pick = rng.permutation(len(by_syn[s]))[:per_class]
        idx += [by_syn[s][j] for j in pick]
        lab += [c] * len(pick)
    templates = json.load(open(Path(meta_dir) / "templates.json"))["shapenet_64"]
    return {"name": "shapenet_cat", "points": torch.from_numpy(np.stack([ds.points(i) for i in idx])),
            "labels": torch.tensor(lab),
            "class_prompts": [[t.format(SHAPENET_SYNSETS[s]) for t in templates] for s in syns]}


def build_reward_sets(names: Sequence[str], root: str, meta_dir: str, per_class: int,
                      seed: int = 0) -> List[Dict[str, object]]:
    out = []
    for n in names:
        if n != "shapenet_cat":
            raise KeyError(f"unknown reward set {n!r}")
        out.append(shapenet_category_set(root, meta_dir, per_class, seed))
    return out
