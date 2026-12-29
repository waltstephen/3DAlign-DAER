#!/usr/bin/env python
"""Attention maps of Uni3D-g and 3DAlign-DAER, drawn from the JSON written by ``scripts/attention_maps.py``.

    python paper/make_attention_maps.py [--results results/attention_maps.json] [--outdir paper_outputs]
        -> <outdir>/attention_maps.{png,pdf}

One column per object (key, spoon, mug, computer, chair, cup); rows: the input point cloud in its own colours, the
Uni3D-g attention heatmap, the 3DAlign-DAER attention heatmap (DAP token importance) and the last-block CLS attention
of the 3DAlign-DAER point tower. Heatmaps are 2-D projections of the per-point weights rasterised on a GRID x GRID
grid (cell = mean weight of its points), shown as log10(cell / panel max) over DECADES decades (the weights are
peaked: a linear scale shows only the top few cells), Gaussian-smoothed, viridis, empty cells dark. One fixed
orthographic view (VIEW) for every object.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
GRID = 28            # raster cells per side
SIGMA = 0.8          # Gaussian smoothing of the raster, in cells
DECADES = 2.0        # colour range: panel max / 10**DECADES .. panel max (log scale)
VIEW = {"up": "y", "azim": 30.0, "elev": 20.0}   # fixed camera for all objects
ROWS = [("uni3d_g", "Uni3D-g\n(last-block CLS attn.)"),
        ("daer_dap", "3DAlign-DAER\n(DAP token importance)"),
        ("daer_cls", "3DAlign-DAER tower\n(last-block CLS attn.)")]
TITLES = {"key": "key", "spoon": "spoon", "mug": "mug", "computer": "computer (monitor)", "chair": "chair",
          "cup": "cup"}
CLOUD_BG = "#c9cdd3"   # mid grey-blue background so white, grey and black objects all show


def project(xyz: np.ndarray, up: str, azim: float, elev: float):
    """Orthographic view: rotate about the up axis by ``azim``, tilt by ``elev``; returns image-plane (u, v), depth."""
    if up == "y":
        X, Y, Z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    elif up == "z":
        X, Y, Z = xyz[:, 0], xyz[:, 2], -xyz[:, 1]
    else:
        raise KeyError(up)
    a, e = np.deg2rad(azim), np.deg2rad(elev)
    x1 = X * np.cos(a) + Z * np.sin(a)
    z1 = -X * np.sin(a) + Z * np.cos(a)
    v = Y * np.cos(e) - z1 * np.sin(e)
    depth = Y * np.sin(e) + z1 * np.cos(e)
    return x1, v, depth


def square_frame(u: np.ndarray, v: np.ndarray, margin: float = 0.06):
    cu, cv = (u.max() + u.min()) / 2, (v.max() + v.min()) / 2
    h = max(u.max() - u.min(), v.max() - v.min()) / 2 * (1 + margin)
    return (u - cu) / h, (v - cv) / h        # in [-1, 1]


def draw_cloud(ax, xyz: np.ndarray, rgb: np.ndarray, view: dict, size: float = 5.0) -> None:
    """Point cloud in its own colours, depth-shaded (far points darker, 55-100 %), drawn far to near."""
    u, v, depth = project(xyz, **view)
    u, v = square_frame(u, v)
    d = (depth - depth.min()) / max(np.ptp(depth), 1e-9)          # 0 = far, 1 = near
    col = np.clip(rgb * (0.55 + 0.45 * d)[:, None], 0, 1)
    order = np.argsort(depth)
    ax.set_facecolor(CLOUD_BG)
    ax.scatter(u[order], v[order], c=col[order], s=size, linewidths=0)
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    r = int(np.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.pad(img, r, mode="edge")
    tmp = np.apply_along_axis(lambda m: np.convolve(m, k, mode="valid"), 0, pad)
    return np.apply_along_axis(lambda m: np.convolve(m, k, mode="valid"), 1, tmp)


def heat_raster(u: np.ndarray, v: np.ndarray, w: np.ndarray) -> np.ndarray:
    """(GRID, GRID) log-scaled, smoothed heatmap in [0, 1] of the weights ``w`` at image-plane positions (u, v)."""
    iu = np.clip(((u + 1) / 2 * GRID).astype(int), 0, GRID - 1)
    iv = np.clip(((1 - (v + 1) / 2) * GRID).astype(int), 0, GRID - 1)   # row 0 = top
    s = np.zeros((GRID, GRID))
    c = np.zeros((GRID, GRID))
    np.add.at(s, (iv, iu), w)
    np.add.at(c, (iv, iu), 1)
    img = np.where(c > 0, s / np.maximum(c, 1), 0.0)
    occ = c > 0
    rel = np.log10(np.maximum(img / max(img[occ].max(), 1e-12), 10 ** -DECADES)) / DECADES + 1   # in [0, 1]
    return gaussian_blur(np.where(occ, rel, 0.0), SIGMA)


def draw(res: dict, outdir: Path, data_name: str) -> list:
    """Figure of the attention-map JSON ``res``; returns the written files."""
    objs = res["objects"]
    outdir.mkdir(parents=True, exist_ok=True)
    n = len(objs)
    fig, axes = plt.subplots(1 + len(ROWS), n, figsize=(1.55 * n + 1.2, 1.55 * (1 + len(ROWS)) + 0.9),
                             gridspec_kw={"wspace": 0.03, "hspace": 0.03}, squeeze=False)
    im = None
    for j, o in enumerate(objs):
        xyz, rgb = np.asarray(o["xyz"]), np.asarray(o["rgb"])
        u, v, _ = project(xyz, **VIEW)
        u, v = square_frame(u, v)
        draw_cloud(axes[0, j], xyz, rgb, VIEW, size=3.0)
        axes[0, j].set_title(f"{TITLES.get(o['slot'], o['slot'])}", fontsize=8, pad=2)
        for i, (key, _) in enumerate(ROWS, start=1):
            img = heat_raster(u, v, np.asarray(o["w"][key]))
            im = axes[i, j].imshow(img, cmap="viridis", vmin=0, vmax=1, interpolation="bilinear",
                                   extent=(-1, 1, -1, 1))
            if key == "daer_dap":     # share of the DAP embedding weight on located tokens (rest: CLS groups)
                sp = sum(s for g, s in o["dap_shares"].items() if not g.endswith("/cls"))
                axes[i, j].text(0.03, 0.03, f"spatial {100 * sp:.1f}%", transform=axes[i, j].transAxes,
                                fontsize=6, color="white")
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")
    axes[0, 0].set_ylabel("object\n(input cloud)", fontsize=8)
    for i, (_, label) in enumerate(ROWS, start=1):
        axes[i, 0].set_ylabel(label, fontsize=8)
    cb = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.012, pad=0.01, shrink=0.6, anchor=(0.0, 0.3))
    cb.set_ticks([0, 0.5, 1])
    cb.set_ticklabels([f"max/{10 ** DECADES:.0f}", f"max/{10 ** (DECADES / 2):.0f}", "max"])
    cb.ax.tick_params(labelsize=7)
    fig.suptitle("Attention heatmap comparison on Objaverse-LVIS test objects (first object of each class; "
                 "log colour scale per panel)", fontsize=9, y=0.995)
    fig.text(0.5, 0.005,
             "3DAlign-DAER attention = text-independent DAP pooling weights incl. the policy calibration; 'spatial' = "
             f"share of the DAP weight on located tokens, the rest is on the CLS groups. Data: {data_name}",
             ha="center", fontsize=6.5, wrap=True)
    files = [outdir / f"attention_maps.{ext}" for ext in ("png", "pdf")]
    for f in files:
        fig.savefig(f, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return files


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results" / "attention_maps.json"))
    ap.add_argument("--outdir", default=str(ROOT / "paper_outputs"))
    args = ap.parse_args()
    res = json.loads(Path(args.results).read_text())
    src = Path(args.results).resolve()
    files = draw(res, Path(args.outdir), str(src.relative_to(ROOT)) if src.is_relative_to(ROOT) else src.name)
    print("wrote", *files)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
