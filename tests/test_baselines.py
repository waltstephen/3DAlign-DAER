"""CPU tests of the pure-Python parts of the baseline drivers (baselines/)."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

B = Path(__file__).resolve().parent.parent / "baselines"
sys.path.insert(0, str(B))


def load(rel: str):
    path = B / rel
    spec = importlib.util.spec_from_file_location(f"baselines_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def odl():
    return load("opendlign/opendlign.py")


def test_projection_maps(odl):
    P = odl.load_projection()
    xyz = torch.rand(2, 500, 3) * 2 - 1
    maps = odl.project(xyz, P)
    assert maps.shape == (2, 10, P["res"], P["res"])
    assert float(maps.min()) == 0.0 and float(maps.max()) == 1.0
    assert (maps[:, :, 0, 0] == 1.0).all()        # corners are background


def test_projection_translation_scale_invariant(odl):
    P = odl.load_projection()
    torch.manual_seed(0)
    xyz = torch.rand(1, 400, 3) * 2 - 1
    d = (odl.project(xyz, P) - odl.project(xyz * 2.5 + torch.tensor([0.3, -1.0, 2.0]), P)).abs()
    # identical up to float rounding at pixel / depth-bin boundaries
    assert float(d.mean()) < 1e-5 and float((d > 1e-4).float().mean()) < 1e-3


def test_projection_view_rotations(odl):
    R = odl.euler2mat(torch.tensor(odl.VIEWS, dtype=torch.float32))
    assert torch.allclose(R @ R.transpose(1, 2), torch.eye(3).expand(10, 3, 3), atol=1e-6)
    k = odl.gauss_kernel(3, 3.0)
    assert k.shape == (1, 1, 1, 3, 3) and abs(float(k.sum()) - 1) < 1e-6


def test_t2s_tokens_match_and_fallback():
    tok = load("t2s_tokens.py")
    vjs = {"word_to_idx": {w: i + 1 for i, w in enumerate(["a", "red", "chair", "with", "leg", "four", ".", "UNK"])},
           "captions": [{"model": "m1", "caption": ["a", "red", "chair", "."]},
                        {"model": "m1", "caption": ["chair", "with", "four", "leg", "."]}]}
    texts = ["Chair with four legs.", "A red chair.", "A zebra table"]
    toks, stats = tok.convert(["m1", "m1", "m2"], texts, vjs)
    assert toks[0] == ["chair", "with", "four", "leg", "."]
    assert toks[1] == ["a", "red", "chair", "."]
    assert toks[2] == ["a", "UNK", "UNK"]
    assert stats["matched_to_released_processed"] == 2 and stats["fallback_captions"] == 1


def test_p2w_token_matching():
    pairs = load("parts2words/p2w_pairs.py")
    cand = [["a", "red", "chair"], ["chair", "with", "four", "leg"]]
    toks, sims = pairs.match_tokens(["Chair with four legs", "a red chair", "blue sofa"], cand, {"blue": 1})
    assert toks == [cand[1], cand[0], ["blue"]]
    assert len(sims) == 2 and sims[1] == 1.0


def test_text2shape_from_scores(tmp_path):
    rf = load("result_files.py")
    caption_shape = np.repeat(np.arange(6), 2)
    uids = [f"s{i}" for i in range(6)]
    sim = np.full((12, 6), -1.0, np.float32)
    sim[np.arange(12), caption_shape] = 1.0          # every caption scores its own shape highest
    sim[1, 3] = 2.0                                   # ... except caption 1, whose shape comes second
    r = rf.text2shape_from_scores(sim, caption_shape, uids, tmp_path, {"model": "toy"})
    assert r["T2S"]["RR@1"] == pytest.approx(100 * 11 / 12) and r["T2S"]["RR@5"] == pytest.approx(100.0)
    assert r["S2T"]["RR@1"] == pytest.approx(100 * 5 / 6) and r["n_captions"] == 12   # shape 3 ranks caption 1 first
    rk = np.load(tmp_path / "rankings.npz")
    assert rk["t2s"].shape == (12, 6) and rk["s2t"].shape == (6, 10)
    assert rk["t2s"][1, 0] == 3 and (np.delete(rk["t2s"][:, 0], 1) == np.delete(caption_shape, 1)).all()
    assert json.loads((tmp_path / "text2shape.json").read_text())["model"] == "toy"
    assert (tmp_path / "shape_ids.txt").read_text().split() == uids


def test_zeroshot_files(tmp_path):
    rf = load("result_files.py")
    logits = torch.eye(6)[:, :6] + 0.01 * torch.arange(6.0)
    target = np.array([0, 1, 2, 3, 4, 0])
    metrics, top5 = rf.zeroshot_set(logits, target)
    assert metrics["n"] == 6 and metrics["top1"] == pytest.approx(500 / 6)
    assert top5.shape == (6, 5) and top5.dtype == np.int32
    rf.write_zeroshot(tmp_path, {"mn40": (metrics, top5, target)}, {"model": "toy"})
    assert json.loads((tmp_path / "zeroshot.json").read_text())["results"]["mn40"]["n"] == 6
    assert (np.load(tmp_path / "mn40.labels.npy") == target).all()


def test_openshape_conventions():
    enc = load("openshape_ulip2/encoders.py")
    pts = torch.from_numpy(np.random.default_rng(0).normal(size=(2048, 6)).astype(np.float32))
    base = [(pts, 3, "chair")]
    x, label, _ = enc.ConventionDataset(base, swap_yz=True)[0]
    assert label == 3 and torch.equal(x[:, 1], pts[:, 2]) and torch.equal(x[:, 2], pts[:, 1])
    y = enc.ConventionDataset(base, swap_yz=True, resample=10000, seed=0)[0][0]
    assert y.shape == (10000, 6)
    assert torch.allclose(y[:, :3].norm(dim=1).max(), torch.tensor(1.0)) and y[:, :3].mean(0).abs().max() < 1e-5
    z = enc.ConventionDataset(base, rgb=0.4)[0][0]
    assert torch.equal(z[:, :3], pts[:, :3]) and (z[:, 3:] == 0.4).all()


def test_fps_shim_matches_ulip_fps():
    shims = load("pointclip_ulip/shims.py")
    zs = load("pointclip_ulip/zeroshot.py")
    xyz = torch.rand(2, 300, 3)
    idx = shims.furthest_point_sample(xyz, 32)
    assert idx.dtype == torch.int32 and (idx[:, 0] == 0).all() and len(set(idx[0].tolist())) == 32
    sel = zs.fps_random_start(xyz, 32, torch.zeros(2, dtype=torch.long))
    assert torch.equal(sel, xyz.gather(1, idx.long().unsqueeze(-1).expand(-1, -1, 3)))
    g = shims.gather_operation(xyz.transpose(1, 2).contiguous(), idx)
    assert torch.equal(g.transpose(1, 2), sel)
    n = zs.pc_normalize(xyz * 3 + 1)
    assert torch.allclose(n.norm(dim=-1).amax(1), torch.ones(2))


def test_scatter_shim_max():
    shims = load("pointclip_ulip/shims.py")
    out = torch.zeros(1, 4)
    shims._scatter(torch.tensor([[1.0, 3.0, 2.0]]), torch.tensor([[1, 1, 3]]), dim=1, out=out, reduce="max")
    assert out.tolist() == [[0.0, 3.0, 0.0, 2.0]]


def test_sca3d_patch(tmp_path, monkeypatch):
    patch = load("sca3d/patch.py")
    src = tmp_path / "clone"
    (src / "SCA3D/models/model_utils").mkdir(parents=True)
    (src / "SCA3D/models/model.py").write_text("import torch\nimport torchtext\n")
    (src / "SCA3D/models/model_utils/emd_util.py").write_text(
        "import cv2\nfrom qpth.qp import QPFunction\n\n\ndef emd_inference_qpth(distance_matrix):\n"
        "    nbatch = distance_matrix.shape[0]\n")
    monkeypatch.setattr(sys, "argv", ["patch.py", str(src), str(tmp_path / "work")])
    assert patch.main() == 0
    m = tmp_path / "work/SCA3D/models"
    assert "torchtext" not in (m / "model.py").read_text()
    emd = (m / "model_utils/emd_util.py").read_text()
    assert emd.startswith("import cv2\n\n") and "    from qpth.qp import QPFunction\n    nbatch" in emd
    assert emd.rstrip().endswith("import emd_inference_opencv_test  # noqa: E402,F811")
    assert (m / "model_utils/emd_parallel.py").exists()
