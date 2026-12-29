#!/usr/bin/env python
"""Shape-id lists of the Text2Shape (ShapeNet chairs + tables) evaluation splits.

    python scripts/prepare_text2shape.py [--t2s-dir $DAER_DATA/text2shape/shapenet] [--splits val test] \
        [--out-dir $DAER_DATA/corpus]

Reads the Text2Shape split files ``processed_captions_<split>.p`` (+ the ``shapenet.json`` vocabulary) and writes
``<out-dir>/t2s_<split>_ids.txt``: every shape of the split as ``<synset>_<model_id>``, sorted, one per line. The
lists are passed to ``scripts/build_splits.py --exclude-ids`` so that no Text2Shape validation / test shape enters
the training splits.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from daer.eval.text2shape import load_split
from daer.paths import env_dir


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--t2s-dir", default=str(env_dir("DAER_DATA") / "text2shape" / "shapenet"),
                    help="Text2Shape dir with processed_captions_<split>.p and shapenet.json")
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--out-dir", default=str(env_dir("DAER_DATA") / "corpus"))
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        uids, _, caps = load_split(args.t2s_dir, split)
        f = out / f"t2s_{split}_ids.txt"
        f.write_text("\n".join(sorted(set(uids))) + "\n")
        print(f"[text2shape] {split}: {len(uids)} shapes, {len(caps)} captions -> {f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
