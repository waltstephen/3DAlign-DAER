"""Shared fixtures of the CPU tests: a small packed corpus written by scripts/pack_corpus.py + scripts/build_splits.py
and the configuration of a small model (Uni3D point tower on a ViT-Tiny backbone, 2-layer OpenCLIP text tower,
randomly initialised; the code paths of configs/daer.yaml)."""
import copy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

WORDS = ["red", "blue", "wooden", "metal", "chair", "table", "lamp", "car", "tall", "round", "small", "white"]
SYNSETS = ["03001627", "04379243", "03636649"]   # chair, table, lamp

SMALL_MODEL = {
    "embed_dim": 64,
    "point_encoder_kind": "uni3d",
    "point_encoder": {"pc_model": "vit_tiny_patch16_224", "pc_feat_dim": 192, "pc_encoder_dim": 64,
                      "num_group": 32, "group_size": 16, "n_frozen_blocks": 10, "ckpt": None},
    "haf_levels": [[32, 1], [8, 4]],
    "text_encoder": "openclip",
    "text_encoder_kwargs": {"model_name": "EVA02-E-14-plus", "text_cfg": {"width": 64, "heads": 2, "layers": 2}},
    "haf": {"n_heads": 4, "dropout": 0.1},
    "haf_weight": 0.5,
    "temperature": 0.017817,
    "distill_weight": 1.0,
    "lr": 1e-4,
    "weight_decay": 0.05,
    "betas": [0.9, 0.98],
    "warmup_steps": 2,
    "total_steps": 6,
    "gather_negatives": True,
}

SMALL_DAP = {"n_queries": 4, "key_dim": 16, "levels": [[8, 4], [4, 2]], "search_every": 1, "reward_per_class": 3,
             "reward_refresh": 1, "reward_batch": 4, "mcts": {"budget": 12, "rollout_depth": 2}}


def run_script(*args: str) -> None:
    subprocess.run([sys.executable, *args], check=True, cwd=ROOT)


@pytest.fixture(scope="session")
def corpus(tmp_path_factory) -> Path:
    """30 random coloured clouds with two captions each, packed in two shards; ids of every second object have the
    ``<synset>_<model id>`` form of the category reward set (three categories). Splits: 4 validation objects."""
    root = tmp_path_factory.mktemp("corpus")
    rng = np.random.default_rng(0)
    (root / "clouds").mkdir()
    rows = ["object_id,caption"]
    for i in range(30):
        uid = f"{SYNSETS[i % 3]}_m{i:03d}" if i % 2 == 0 else f"obj{i:03d}"
        xyz = rng.normal(size=(700, 3)) * (1 + i % 4)
        rgb = rng.uniform(size=(700, 3))
        np.save(root / "clouds" / f"{uid}.npy", np.concatenate([xyz, rgb], 1).astype(np.float32))
        rows += [f"{uid},a {' '.join(rng.choice(WORDS, 4))}" for _ in range(2)]
    (root / "captions.csv").write_text("\n".join(rows) + "\n")
    out = root / "packed"
    run_script("scripts/pack_corpus.py", "--captions", str(root / "captions.csv"), "--points-dir",
               str(root / "clouds"), "--out", str(out), "--n-points", "512", "--shard-size", "16", "--workers", "1")
    run_script("scripts/build_splits.py", "--root", str(out), "--captions", str(root / "captions.csv"),
               "--n-query", "0", "--n-val", "4")
    return out


@pytest.fixture
def small_config(corpus):
    """``small_config(dap=None, **model_keys)`` -> full config dict (data / model / trainer) on the test corpus."""

    def make(dap=None, **model):
        m = {**copy.deepcopy(SMALL_MODEL), **model}
        if dap is not None:
            m["dap"] = {**copy.deepcopy(SMALL_DAP), **dap}
        return {
            "seed": 42,
            "data": {"batch_size": 4, "num_workers": 0, "use_augment": True,
                     "dataset": {"root": str(corpus), "n_points": 256, "rgb_drop_prob": 0.5}},
            "model": m,
            "trainer": {"max_steps": 2, "accelerator": "cpu", "devices": 1, "log_every_n_steps": 1,
                        "num_sanity_val_steps": 0, "limit_val_batches": 1, "enable_progress_bar": False},
        }

    return make
