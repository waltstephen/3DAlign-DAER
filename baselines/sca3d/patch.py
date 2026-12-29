#!/usr/bin/env python
"""Copy the SCA3D clone to a working copy with three edits (each asserted to match exactly once):

1. ``SCA3D/models/model.py``: drop the unused ``import torchtext`` (torchtext pins another torch version).
2. ``SCA3D/models/model_utils/emd_util.py``: ``emd_inference_opencv_test`` -> ``emd_parallel.py`` (same
   ``cv2.EMD`` per pair, fork pool).
3. ``SCA3D/models/model_utils/emd_util.py``: ``from qpth.qp import QPFunction`` moved into ``emd_inference_qpth``,
   the only user (SCA3D never calls it).

    python baselines/sca3d/patch.py <clone> <working copy>
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sub(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    if text.count(old) != 1:
        raise SystemExit(f"{path}: expected one match, found {text.count(old)}: {old[:80]!r}")
    path.write_text(text.replace(old, new))


def main() -> int:
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(".git"))
    m = dst / "SCA3D"
    sub(m / "models/model.py", "import torchtext\n", "")
    emd = m / "models/model_utils/emd_util.py"
    shutil.copy(HERE / "emd_parallel.py", m / "models/model_utils/emd_parallel.py")
    sub(emd, "from qpth.qp import QPFunction\n", "")
    sub(emd, "    nbatch = distance_matrix.shape[0]\n",
        "    from qpth.qp import QPFunction\n    nbatch = distance_matrix.shape[0]\n")
    with open(emd, "a") as fh:
        fh.write("\n\nfrom SCA3D.models.model_utils.emd_parallel import emd_inference_opencv_test  # noqa: E402,F811\n")
    print("patched", dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
