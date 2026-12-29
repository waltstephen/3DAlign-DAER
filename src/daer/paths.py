"""Default locations of data, models, runs, results and caches.

Every location is an environment variable with a default relative to the repository root:

* ``DAER_DATA``    (``data/``): ``corpus/`` packed training corpus, ``test_datasets/`` Uni3D test sets,
  ``text2shape/`` Text2Shape + Parts2Words files, ``retrieval_1m/`` gallery / query id lists;
* ``DAER_MODELS``  (``models/``): ``uni3d/uni3d-{g,b,l}/model.pt``, ``eva02_e14p/open_clip_model.safetensors``;
* ``DAER_RUNS``    (``runs/``): one directory per training run;
* ``DAER_RESULTS`` (``results/``): evaluation outputs;
* ``DAER_WORK``    (``work/``): embeddings, token caches and other intermediate files.

YAML configs refer to them as ``${DAER_DATA}`` etc. (expanded by :func:`expand`).
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
DEFAULTS = {"DAER_DATA": "data", "DAER_MODELS": "models", "DAER_RUNS": "runs", "DAER_RESULTS": "results",
            "DAER_WORK": "work"}
_VAR = re.compile(r"\$\{(DAER_[A-Z]+)\}")


def env_dir(name: str) -> Path:
    """Value of the environment variable ``name`` (one of :data:`DEFAULTS`), else its repository default."""
    return Path(os.environ.get(name) or REPO / DEFAULTS[name])


def expand(value: Any) -> Any:
    """Replace ``${DAER_*}`` in every string of a (nested) config value by :func:`env_dir`."""
    if isinstance(value, str):
        return _VAR.sub(lambda m: str(env_dir(m.group(1))), value)
    if isinstance(value, dict):
        return {k: expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand(v) for v in value]
    return value
