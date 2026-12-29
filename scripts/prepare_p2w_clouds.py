#!/usr/bin/env python
"""Parts2Words point clouds of the Text2Shape test shapes (input of scripts/eval_text2shape.py).

    python scripts/prepare_p2w_clouds.py [--p2w $DAER_DATA/text2shape/parts2words] \
        [--t2s-dir $DAER_DATA/text2shape/shapenet] [--split test] [--out $DAER_DATA/text2shape/p2w.test.npz]

``--p2w`` is the Parts2Words data release (``p2w_data.zip`` or its extracted directory) with
``shapenetv2_level_1.pkl``: ShapeNet model id -> list whose first entry is the coloured cloud of the shape
(10,000 points, xyz + rgb in [0, 1], sampled from the ShapeNet mesh). The shapes of the Text2Shape split
(``processed_captions_<split>.p``, first-appearance order) that have such a cloud are written, in that order, to an npz
with ``uids`` (``<synset>_<model_id>``) and ``points`` (n, 10000, 6) float16. The clouds keep the axes of the
Parts2Words release (they match the Uni3D input convention); for the test split this gives the 1,429 shapes of the
Text2Shape benchmark.
"""
from __future__ import annotations

import argparse
import pickle
import sys
import zipfile
from pathlib import Path
from typing import List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from daer.eval.text2shape import load_split
from daer.paths import env_dir

PKL = "shapenetv2_level_1.pkl"


def load_clouds(p2w: str) -> dict:
    """``model_id -> [cloud, ...]`` of ``shapenetv2_level_1.pkl`` from the zip or the extracted directory."""
    if zipfile.is_zipfile(p2w):
        with zipfile.ZipFile(p2w) as z, z.open(PKL) as fh:
            return pickle.load(fh)
    with open(Path(p2w) / PKL, "rb") as fh:
        return pickle.load(fh)


def p2w_cloud(clouds: dict, uid: str) -> Optional[np.ndarray]:
    """(P, 6) float32 cloud of ``<synset>_<model_id>``, None if the release has no cloud for the shape."""
    c = clouds.get(uid.split("_", 1)[1])
    return None if c is None else np.asarray(c[0], np.float32)


def collect(clouds: dict, uids: List[str]) -> Tuple[List[str], np.ndarray]:
    """Shapes of ``uids`` (in order) that have a cloud and their clouds stacked as float16."""
    keep, pts = [], []
    for u in uids:
        c = p2w_cloud(clouds, u)
        if c is None:
            continue
        keep.append(u)
        pts.append(c.astype(np.float16))
    return keep, np.stack(pts)


def main() -> int:
    t2s = env_dir("DAER_DATA") / "text2shape"
    ap = argparse.ArgumentParser()
    ap.add_argument("--p2w", default=str(t2s / "parts2words"),
                    help="Parts2Words data release: p2w_data.zip or its extracted directory")
    ap.add_argument("--t2s-dir", default=str(t2s / "shapenet"),
                    help="Text2Shape dir with processed_captions_<split>.p and shapenet.json")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default=None, help="default: $DAER_DATA/text2shape/p2w.<split>.npz")
    args = ap.parse_args()

    clouds = load_clouds(args.p2w)
    uids, _, _ = load_split(args.t2s_dir, args.split)
    keep, pts = collect(clouds, uids)
    out = Path(args.out or t2s / f"p2w.{args.split}.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, uids=np.array(keep), points=pts)
    print(f"[p2w] {args.split}: {len(uids)} Text2Shape shapes, {len(keep)} with a Parts2Words cloud "
          f"{tuple(pts.shape)} -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
