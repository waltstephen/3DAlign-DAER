#!/usr/bin/env python
"""Train 3DAlign-DAER (one phase per call; the run scripts are configs/daer_phase1.sh, daer_phase1b.sh, daer.sh).

    python scripts/train.py --config configs/daer.yaml --output-dir runs/<run> [--ckpt-every N] \
        [--init-from <ckpt> --init-mode full|weights] [--skip-final-validate] [key.sub=value ...]

Multi-GPU: launch with ``torchrun`` (scripts/train.sh); Lightning picks up the torchrun environment.
``--output-dir`` receives ``logs/version_0/{hparams.yaml,metrics.csv}`` and ``ckpt/last.ckpt`` (every
``--ckpt-every`` steps, written to ``last.ckpt.tmp`` and renamed). A complete ``last.ckpt`` there is resumed, so an
interrupted run continues with the same command. ``--init-from`` starts a new run from another run's checkpoint with
its optimizer, schedule and step counter (``full``) or with its weights only (``weights``).
"""
from __future__ import annotations

import argparse
import os
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.plugins import TorchCheckpointIO

from daer.config import apply_overrides, build_datamodule, build_module, load_yaml
from daer.utils import get_logger, seed_everything


class AtomicCheckpointIO(TorchCheckpointIO):
    """Write ``<path>.tmp`` and rename it over ``<path>``: an interruption during the write leaves the previous
    ``last.ckpt`` intact."""

    def save_checkpoint(self, checkpoint, path, storage_options=None) -> None:
        tmp = f"{path}.tmp"
        super().save_checkpoint(checkpoint, tmp, storage_options=storage_options)
        os.replace(tmp, path)


def intact(path: Path) -> bool:
    """torch.save writes a zip archive; a truncated or empty file lacks the end-of-central-directory record."""
    try:
        with zipfile.ZipFile(path) as z:
            return bool(z.namelist())
    except (zipfile.BadZipFile, OSError):
        return False


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--ckpt-every", type=int, default=0, help="save ckpt/last.ckpt every N steps (0: per epoch)")
    parser.add_argument("--init-from", type=str, default=None)
    parser.add_argument("--init-mode", choices=["full", "weights"], default="full")
    parser.add_argument("--skip-final-validate", action="store_true")
    parser.add_argument("overrides", nargs="*", help="key.sub=value config overrides")
    args = parser.parse_args()

    log = get_logger("daer.train")
    cfg = apply_overrides(load_yaml(args.config), args.overrides)
    seed_everything(int(cfg.get("seed", 0)))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    dm = build_datamodule(cfg)
    module = build_module(cfg)

    out_dir = Path(args.output_dir)
    trainer_cfg = dict(cfg.get("trainer", {}))
    trainer_cfg.setdefault("default_root_dir", str(out_dir))
    callbacks = []
    if args.ckpt_every > 0:
        callbacks.append(ModelCheckpoint(dirpath=str(out_dir / "ckpt"), every_n_train_steps=args.ckpt_every,
                                         save_last=True, save_top_k=0, filename="{step}"))
        trainer_cfg.setdefault("enable_checkpointing", True)
    if callbacks or trainer_cfg.get("logger", True):
        callbacks.append(LearningRateMonitor(logging_interval="step"))
        trainer_cfg["logger"] = CSVLogger(str(out_dir), name="logs")

    trainer = pl.Trainer(callbacks=callbacks, plugins=[AtomicCheckpointIO()], **trainer_cfg)

    ckpt_path = None
    last = out_dir / "ckpt" / "last.ckpt"
    if last.exists() and not intact(last):
        # every rank takes this branch (a rank that checks after another removed it sees no file: same outcome);
        # with the file left in place, ModelCheckpoint would save this run under a suffixed name next to it
        log.warning("removing %s: incomplete checkpoint", last)
        last.unlink(missing_ok=True)
    if last.exists():
        ckpt_path = str(last)
        log.info("resuming from %s", ckpt_path)
    elif args.init_from:
        if args.init_mode == "full":
            ckpt_path = args.init_from
            log.info("initialising (weights + optimizer + step) from %s", ckpt_path)
        else:
            module.load_trainable(args.init_from)
            log.info("initialising weights from %s", args.init_from)

    trainer.fit(module, datamodule=dm, ckpt_path=ckpt_path)
    if not args.skip_final_validate:
        trainer.validate(module, datamodule=dm)
    if int(os.environ.get("RANK", "0")) == 0:
        log.info("training complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
