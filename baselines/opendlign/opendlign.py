#!/usr/bin/env python
"""OpenDlign (github Yebulabula/OpenDlign, weights HF OpenDlign/OpenDlign-Models ``ViT-H-14-quickgelu.pth``) on the
1M-object retrieval benchmark: gallery and query embeddings in the layout read by ``scripts/retrieval_1m.py knn``.

OpenDlign encodes depth maps. Its release contains the model code (vendored ``open_clip`` with a ``depth_branch``)
and depth maps of its own evaluation sets, but not the point-cloud -> depth-map projection, so ``project`` renders
the gallery point clouds with the PointCLIP V2 realistic projection (yangyangyang127/PointCLIP_V2
``zeroshot_cls/trainers/mv_utils_zs.py``: 10 views, bounding-box normalisation, ``obj_ratio``, ``depth_bias``,
max-pool densification, Gaussian smoothing, ``1 - depth / max``) with the settings in ``projection.json``.
Inference follows OpenDlign's ``model.py``: views 0-4 through the ``rgb_branch``, views 5-9 through the
``depth_branch``, ImageNet normalisation, object embedding = mean of the L2-normalised view embeddings.

    torchrun --nproc-per-node 4 baselines/opendlign/opendlign.py --repo <OpenDlign clone> --ckpt <ckpt> \
        --corpus $DAER_DATA/corpus --part gallery --out-dir <emb dir>
    python baselines/opendlign/opendlign.py --repo <OpenDlign clone> --ckpt <ckpt> \
        --corpus $DAER_DATA/corpus --part query --out-dir <emb dir>

Writes ``<out-dir>/gallery.points.npy`` (fp16, L2-normalised) + ``gallery.labels.npy`` or ``query.texts.npy`` +
``query.labels.npy`` (labels = split labels, int32) and ``<part>.meta.json``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
TRANS = -1.5
# PointCLIP V2 view set: rotation per view, then the bias rotation that reveals more of the surface
VIEWS = [[np.pi / 4, 0, np.pi / 2], [3 * np.pi / 4, 0, np.pi / 2], [5 * np.pi / 4, 0, np.pi / 2],
         [7 * np.pi / 4, 0, np.pi / 2], [0, 0, np.pi / 2], [np.pi / 2, 0, np.pi / 2], [np.pi, 0, np.pi / 2],
         [3 * np.pi / 2, 0, np.pi / 2], [0, -np.pi / 2, np.pi / 2], [0, np.pi / 2, np.pi / 2]]
BIAS = [[0, np.pi / 9, 0]] * 8 + [[0, np.pi / 15, 0]] * 2
SPLITS = {"gallery": "retrieval_1m_gallery", "query": "retrieval_1m_query"}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_projection(path: str | Path = HERE / "projection.json") -> dict:
    return json.loads(Path(path).read_text())


def euler2mat(a: torch.Tensor) -> torch.Tensor:
    """(V, 3) Euler angles (x, y, z) -> (V, 3, 3) rotation matrices R = Rx @ Ry @ Rz."""
    x, y, z = a[:, 0], a[:, 1], a[:, 2]
    o, i = torch.zeros_like(z), torch.ones_like(z)
    zm = torch.stack([z.cos(), -z.sin(), o, z.sin(), z.cos(), o, o, o, i], 1).view(-1, 3, 3)
    ym = torch.stack([y.cos(), o, y.sin(), o, i, o, -y.sin(), o, y.cos()], 1).view(-1, 3, 3)
    xm = torch.stack([i, o, o, o, x.cos(), -x.sin(), o, x.sin(), x.cos()], 1).view(-1, 3, 3)
    return xm @ ym @ zm


def gauss_kernel(k: int, sigma: float) -> torch.Tensor:
    """Normalised (1, 1, 1, k, k) Gaussian kernel (in-plane smoothing of every depth slice)."""
    xs = torch.arange(k, dtype=torch.float32) - k // 2
    g = torch.exp(-xs ** 2 / (2 * sigma ** 2))
    g = g[:, None] * g[None, :]
    return (g / g.sum())[None, None, None]


def project(xyz: torch.Tensor, P: dict) -> torch.Tensor:
    """xyz (B, N, 3) -> depth maps (B, 10, res, res) in [0, 1], background 1."""
    b = xyz.shape[0]
    dev = xyz.device
    R1 = euler2mat(torch.tensor(VIEWS, dtype=torch.float32, device=dev)).transpose(1, 2)
    R2 = euler2mat(torch.tensor(BIAS, dtype=torch.float32, device=dev)).transpose(1, 2)
    tr = torch.tensor([-0.5, -0.5, TRANS], device=dev)
    v = len(VIEWS)
    p = torch.repeat_interleave(xyz, v, 0)
    p = p @ R1.repeat(b, 1, 1) @ R2.repeat(b, 1, 1) - tr
    res, dep = P["res"], P["depth"]
    pmax, pmin = p.max(1)[0], p.min(1)[0]
    p = (p - ((pmax + pmin) / 2)[:, None]) / (pmax - pmin).max(-1)[0][:, None, None] * 2.0
    p[:, :, :2] = p[:, :, :2] * P["obj_ratio"]
    x = ((p[:, :, 0] + 1) / 2 * res).ceil().clamp(1, res - 2)
    y = ((p[:, :, 1] + 1) / 2 * res).ceil().clamp(1, res - 2)
    z = ((p[:, :, 2] + 1) / 2 + P["depth_bias"]) / (1 + P["depth_bias"]) * (dep - 2)
    zi = z.ceil()
    z = z.clamp(1, dep - 2)
    coord = (zi * res * res + y * res + x).long().clamp(0, dep * res * res - 1)
    grid = torch.zeros(b * v, dep * res * res, device=dev)
    grid.scatter_reduce_(1, coord, z, reduce="amax", include_self=True)
    g = grid.view(b * v, 1, dep, res, res).transpose(3, 4)            # PointCLIP V2 permute((0, 1, 3, 2))
    pz, pxy = P["pool_z"], P["pool_xy"]
    g = F.max_pool3d(g, (pz, pxy, pxy), stride=1, padding=(pz // 2, pxy // 2, pxy // 2))
    k = P["ksize"]
    g = F.conv3d(g, gauss_kernel(k, P["sigma_s"]).to(dev), padding=(0, k // 2, k // 2))
    img = g.amax(2)[:, 0]
    img = img / img.flatten(1).max(1)[0].clamp_min(1e-8)[:, None, None]
    return (1 - img).view(b, v, res, res)


def load_model(repo: str, ckpt: str, dev: torch.device):
    sys.path.insert(0, repo)                     # the vendored open_clip (with depth_branch) shadows the pip one
    import open_clip

    assert str(Path(open_clip.__file__).resolve()).startswith(str(Path(repo).resolve())), open_clip.__file__
    from model import OpenDlign

    clip_model, _, _ = open_clip.create_model_and_transforms("ViT-H-14-quickgelu", pretrained=None)
    tok = open_clip.get_tokenizer("ViT-H-14-quickgelu")
    m = OpenDlign(clip_model, tok)
    m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["model_state_dict"], strict=True)
    return m.to(dev).eval(), tok


@torch.no_grad()
def view_embeddings(m, maps: torch.Tensor) -> torch.Tensor:
    """maps (B, 10, H, W) in [0, 1] -> L2-normalised per-view embeddings (B, 10, D)."""
    x = maps.unsqueeze(2).expand(-1, -1, 3, -1, -1)
    x = (x - MEAN.to(x.device)) / STD.to(x.device)
    out = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for j in range(maps.shape[1]):
            e = m.encode_image(x[:, j].contiguous(), state="depth_branch" if j >= 5 else "rgb_branch")
            out.append(F.normalize(e.float(), dim=-1))
    return torch.stack(out, 1)


@torch.no_grad()
def text_embeddings(m, tok, texts, dev, bs: int = 256) -> torch.Tensor:
    out = []
    for i in range(0, len(texts), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            e = m.clip_model.encode_text(tok(texts[i:i + bs]).to(dev))
        out.append(F.normalize(e.float(), dim=-1).cpu())
    return torch.cat(out)


class XYZ(torch.utils.data.Dataset):
    """xyz of the packed split rows (10,000 points, deterministic per-row subsampling, centred unit sphere)."""

    def __init__(self, ds, lo: int, hi: int):
        self.ds, self.lo, self.hi = ds, lo, hi

    def __len__(self) -> int:
        return self.hi - self.lo

    def __getitem__(self, i: int) -> torch.Tensor:
        return torch.from_numpy(self.ds.points(self.lo + i)[:, :3])


def embed_gallery(m, ds, P: dict, out: Path, dev, batch_size: int, workers: int) -> None:
    """Each torchrun rank embeds a contiguous slice into ``gallery.part<rank>.npy``; rank 0 concatenates."""
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    n = len(ds)
    lo, hi = n * rank // world, n * (rank + 1) // world
    part = lambda r: out / f"gallery.part{r}.npy"  # noqa: E731
    if not part(rank).exists():
        dl = torch.utils.data.DataLoader(XYZ(ds, lo, hi), batch_size=batch_size, num_workers=workers, pin_memory=True)
        emb, t0 = [], time.time()
        for k, xyz in enumerate(dl):
            E = view_embeddings(m, project(xyz.to(dev, non_blocking=True).float(), P))
            emb.append(F.normalize(E.mean(1), dim=-1).half().cpu())
            if rank == 0 and k % 200 == 0:
                print(f"[opendlign] {k * batch_size}/{hi - lo} {time.time() - t0:.0f}s", flush=True)
        np.save(out / f"gallery.part{rank}.tmp.npy", torch.cat(emb).numpy())
        os.replace(out / f"gallery.part{rank}.tmp.npy", part(rank))
    if rank != 0:
        return
    while not all(part(r).exists() for r in range(world)):
        time.sleep(10)
    np.save(out / "gallery.points.npy", np.concatenate([np.load(part(r)) for r in range(world)]))
    for r in range(world):
        part(r).unlink()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="OpenDlign clone")
    ap.add_argument("--ckpt", required=True, help="ViT-H-14-quickgelu.pth")
    ap.add_argument("--corpus", required=True, help="packed corpus root with the retrieval_1m splits")
    ap.add_argument("--part", required=True, choices=sorted(SPLITS))
    ap.add_argument("--proj", default=str(HERE / "projection.json"))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()

    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    m, tok = load_model(a.repo, a.ckpt, dev)      # before any import that could load the pip open_clip
    from daer.data.packed import PackedPointText

    P = load_projection(a.proj)
    ds = PackedPointText(a.corpus, SPLITS[a.part], n_points=10000)
    if a.part == "gallery":
        embed_gallery(m, ds, P, out, dev, a.batch_size, a.workers)
    else:
        texts = [ds.caption(i) for i in range(len(ds))]
        np.save(out / "query.texts.npy", text_embeddings(m, tok, texts, dev).numpy().astype(np.float16))
    if int(os.environ.get("RANK", 0)) == 0:
        np.save(out / f"{a.part}.labels.npy", np.asarray(ds.label[: len(ds)], np.int32))
        meta = {"model": "OpenDlign ViT-H-14-quickgelu", "ckpt": Path(a.ckpt).name, "projection": P,
                "split": SPLITS[a.part], "n": len(ds)}
        (out / f"{a.part}.meta.json").write_text(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parents[1] / "src"))
    raise SystemExit(main())
