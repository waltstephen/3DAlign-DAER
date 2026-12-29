"""Configurations: the hparams of the released runs (tests/data, weight paths relative to the repository) load into
DAERConfig / DAPConfig / AttnMCTSConfig, and configs/*.yaml with the overrides of the launch scripts give the model
settings of those runs."""
import re
from pathlib import Path

import pytest
import yaml

from daer.config import apply_overrides, load_yaml
from daer.mcts.attention import AttnMCTSConfig
from daer.models.dap import DAPConfig
from daer.models.daer import DAERConfig
from daer.paths import REPO

DATA = Path(__file__).parent / "data"
RUNS = {"daer_phase1": "configs/daer.yaml", "daer_phase1b": "configs/daer_dap.yaml", "daer": "configs/daer_dap.yaml"}
NOT_IN_CONFIG = {"mcts", "mcts_start_step", "reward", "reward_alpha", "reward_kwargs"}   # accepted, not read


@pytest.mark.parametrize("run", list(RUNS))
def test_released_hparams_build(run):
    hp = yaml.safe_load((DATA / f"hparams_{run}.yaml").read_text())
    cfg = DAERConfig(**hp)
    if cfg.dap is not None:
        AttnMCTSConfig(**DAPConfig(**cfg.dap).mcts)
    assert (cfg.dap is None) == (run == "daer_phase1")


@pytest.mark.parametrize("run", list(RUNS))
def test_launch_scripts_give_released_settings(run, monkeypatch):
    monkeypatch.setenv("DAER_MODELS", "models")
    script = (REPO / "configs" / f"{run}.sh").read_text()
    overrides = re.findall(r"\b(model\.[\w.]+=\S+)", script)
    model = apply_overrides(load_yaml(REPO / RUNS[run]), overrides)["model"]
    hp = yaml.safe_load((DATA / f"hparams_{run}.yaml").read_text())
    for k, v in hp.items():
        if k not in NOT_IN_CONFIG:
            assert model[k] == v, k
    assert set(model) <= set(hp)


def test_overrides_keep_numbers_numeric():
    cfg = apply_overrides({"model": {"lr": 1e-4}}, ["model.lr=1e-5", "model.dap.mcts.budget=50", "trainer.precision=32"])
    assert cfg["model"]["lr"] == 1e-5 and cfg["model"]["dap"]["mcts"]["budget"] == 50
    assert cfg["trainer"]["precision"] == 32
