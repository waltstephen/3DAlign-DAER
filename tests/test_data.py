import json

import numpy as np
import torch

from daer.data import PackedPointText, PairDataModule, collate_pairs
from daer.data.reward_sets import build_reward_sets
from daer.paths import REPO


def test_packed_corpus_layout_and_splits(corpus):
    names = sorted(p.name for p in (corpus / "shards").glob("*.ids.txt"))
    assert names == ["shard_00.ids.txt", "shard_01.ids.txt"]
    xyz = np.load(corpus / "shards" / "shard_00.xyz.npy")
    rgb = np.load(corpus / "shards" / "shard_00.rgb.npy")
    assert xyz.shape == (16, 512, 3) and xyz.dtype == np.float16 and rgb.dtype == np.uint8
    assert np.load(corpus / "shards" / "shard_01.valid.npy").all()
    meta = json.loads((corpus / "splits_meta.json").read_text())
    assert meta["n_objects"] == 30 and meta["n_val"] == 4 and meta["n_train_pairs"] == 52 and meta["n_query"] == 0
    train, val = PackedPointText(corpus, "train"), PackedPointText(corpus, "val")
    assert len(train) == 52 and len(val) == 4
    key = lambda ds, i: (int(ds.shard[i]), int(ds.row[i]))  # noqa: E731
    assert not {key(val, i) for i in range(4)} & {key(train, i) for i in range(52)}


def test_packed_dataset_roundtrip(tmp_path):
    (tmp_path / "shards").mkdir()
    xyz = np.random.default_rng(0).normal(size=(3, 20, 3)).astype(np.float16)
    rgb = np.arange(3 * 20 * 3, dtype=np.uint8).reshape(3, 20, 3)
    np.save(tmp_path / "shards" / "src_00.xyz.npy", xyz)
    np.save(tmp_path / "shards" / "src_00.rgb.npy", rgb)
    caps = ["a red chair", "un vase bleu \u00e9maill\u00e9"]
    b = [c.encode() for c in caps]
    np.savez(tmp_path / "train.npz", shard=np.zeros(2, np.int16), row=np.array([2, 0], np.int32),
             label=np.array([5, -1], np.int32), cap_off=np.array([0, len(b[0]), len(b[0]) + len(b[1])]),
             shard_names=np.array(["src_00"]))
    (tmp_path / "train.captions.bin").write_bytes(b"".join(b))
    ds = PackedPointText(tmp_path, "train", n_points=20)
    assert len(ds) == 2 and len(PackedPointText(tmp_path, "train", n_points=20, limit=1)) == 1
    s = ds[1]
    assert s.text == caps[1] and s.label == -1
    p = s.points.numpy()
    assert np.allclose(p[:, 3:], rgb[0] / 255.0, atol=1e-6)                    # row 0, colour untouched
    assert np.isclose(np.linalg.norm(p[:, :3], axis=1).max(), 1.0, atol=1e-5)   # unit sphere
    assert ds[0].label == 5 and ds[0].text == caps[0]
    # axis_map.json rotates the clouds of a shard-name prefix on read
    M = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], np.float32)
    (tmp_path / "axis_map.json").write_text(json.dumps({"src": M.tolist()}))
    q = PackedPointText(tmp_path, "train", n_points=20)[1].points.numpy()
    assert np.allclose(q[:, :3], p[:, :3] @ M, atol=1e-5)


def test_datamodule_batches(corpus):
    dm = PairDataModule({"root": str(corpus), "n_points": 128, "rgb_drop_prob": 1.0}, batch_size=4)
    dm.setup("fit")
    batch = next(iter(dm.train_dataloader()))
    assert batch["points"].shape == (4, 128, 6) and len(batch["text"]) == 4
    assert torch.allclose(batch["points"][..., 3:], torch.tensor(0.4))           # RGB drop
    val = next(iter(dm.val_dataloader()))
    assert val["points"].shape == (4, 128, 6) and not torch.allclose(val["points"][..., 3:], torch.tensor(0.4))
    again = collate_pairs([dm._val[i] for i in range(4)])
    assert torch.equal(again["points"], val["points"])                          # validation clouds are fixed


def test_category_reward_set(corpus):
    (rs,) = build_reward_sets(["shapenet_cat"], str(corpus), str(REPO / "configs" / "uni3d_meta"), per_class=3, seed=0)
    assert rs["name"] == "shapenet_cat"
    assert rs["points"].shape == (9, 512, 6) and rs["labels"].tolist() == [0] * 3 + [1] * 3 + [2] * 3
    assert "chair" in rs["class_prompts"][0][0] and "lamp" in rs["class_prompts"][1][0]
    assert "table" in rs["class_prompts"][2][0]
