"""End-to-end: phase-1 training with scripts/train.py on the small model, checkpoint trimming, weights-only export
(scripts/export_checkpoint.py) and loading through the evaluation loader (daer.eval.common.load_model)."""
import subprocess
import sys

import pytorch_lightning as pl
import torch
import yaml

from daer.config import build_datamodule, build_module
from daer.eval.common import load_model
from daer.models.daer import DAERConfig
from daer.paths import REPO as ROOT


def test_training_steps_update_only_trainable_tensors(small_config):
    pl.seed_everything(0)
    cfg = small_config()
    module = build_module(cfg)
    before = {k: v.clone() for k, v in module.state_dict().items()}
    trainer = pl.Trainer(max_steps=2, accelerator="cpu", devices=1, enable_progress_bar=False,
                         enable_checkpointing=False, logger=False, limit_val_batches=1, val_check_interval=2)
    trainer.fit(module, datamodule=build_datamodule(cfg))
    keys = module.trainable_state_keys()
    changed = {k for k, v in module.state_dict().items() if not torch.equal(before[k], v)}
    assert changed and changed <= keys | {k for k in before if "running_" in k or "num_batches" in k}
    assert any(k.startswith("point_encoder.visual.blocks.11.") for k in changed)
    assert not any(k.startswith(("point_encoder.visual.blocks.0.", "text_encoder.", "point_encoder.teacher."))
                   for k in changed)
    assert "val/R@1" in trainer.callback_metrics and torch.isfinite(trainer.callback_metrics["train/loss"])


def test_train_export_and_load(small_config, tmp_path):
    cfg = small_config()
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    run = tmp_path / "run"
    subprocess.run([sys.executable, "scripts/train.py", "--config", str(tmp_path / "cfg.yaml"), "--output-dir", str(run),
                    "--ckpt-every", "2"], check=True, cwd=ROOT)
    last = run / "ckpt" / "last.ckpt"
    assert (run / "logs" / "version_0" / "hparams.yaml").exists() and (run / "logs" / "version_0" / "metrics.csv").exists()
    ck = torch.load(last, map_location="cpu", weights_only=False)
    assert ck["global_step"] == 2 and "optimizer_states" in ck
    assert not any(k.startswith(("text_encoder.", "point_encoder.teacher.", "point_encoder.visual.blocks.0."))
                   for k in ck["state_dict"])
    DAERConfig(**yaml.safe_load((run / "logs" / "version_0" / "hparams.yaml").read_text()))

    out = tmp_path / "daer.ckpt"
    subprocess.run([sys.executable, "scripts/export_checkpoint.py", "--ckpt", str(last), "--out", str(out)], check=True,
                   cwd=ROOT)
    ex = torch.load(out, map_location="cpu", weights_only=False)
    assert set(ex) == {"state_dict", "hyper_parameters"}
    assert set(ex["state_dict"]) == set(ck["state_dict"])
    for k, v in ck["state_dict"].items():
        assert torch.equal(ex["state_dict"][k], v), k
    DAERConfig(**ex["hyper_parameters"])

    module, _ = load_model(str(tmp_path / "cfg.yaml"), str(out), [], torch.device("cpu"))
    assert not module.training
    sd = module.state_dict()
    for k, v in ex["state_dict"].items():
        assert torch.equal(sd[k], v), k
    pts = torch.rand(2, 256, 6)
    with torch.no_grad():
        e = module.encode_points(pts, levels=False)["global"]
    assert e.shape == (2, 64)
