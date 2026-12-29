"""3DAlign-DAER LightningModule.

Towers: the Uni3D-g point tower (:mod:`daer.models.uni3d_point`; top blocks, final norms and projection trained) and
the frozen OpenCLIP EVA02-E-14-plus text tower (:mod:`daer.models.clip_text`). Loss of a training step::

    L = InfoNCE(E, t) + haf_weight * InfoNCE(HAF(text tokens, point levels), t) + distill_weight * mean(1 - cos(z, z0))

with ``E`` the 3D embedding (the CLS embedding of the point tower, or with ``dap`` the DAP pooling of
:mod:`daer.models.dap`), ``t`` the text embedding, ``z`` / ``z0`` the CLS embeddings of the fine-tuned tower and of
the frozen copy of its initial top blocks, and a learnable logit scale (initialised at ``1 / temperature``, at most
100). With ``gather_negatives`` the InfoNCE negatives are gathered over all GPUs.

MCTS attention policy (``dap.mcts_start_step`` on, every ``dap.search_every`` steps): before the step's loss is
computed, rank 0 searches over edits of the DAP calibration ``C`` (:mod:`daer.mcts.attention`) and the chosen edit is
broadcast to every rank. The hybrid reward of a candidate ``C`` relative to the current one is
``R = alpha * R_int + (1 - alpha) * R_ext``: ``R_int`` = decrease of the InfoNCE loss of the current batch,
``R_ext`` = gain of the category-retrieval score on the reward set (:mod:`daer.data.reward_sets`). The same
calibrated attention is used for the step's loss and at inference.

Optimiser: AdamW (``betas``; weight decay on matrices only), linear warm-up for ``warmup_steps`` and cosine decay to 0
at ``total_steps``; the DAP queries / keys use ``dap.lr`` and the gate ``dap.gate_lr``. Checkpoints hold the
trainable tensors only (plus HAF, the DAP pooling with ``C`` and the logit scale); the frozen tower parts are rebuilt
from the Uni3D / OpenCLIP weight files.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pytorch_lightning as pl
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from daer.losses.contrastive import bidirectional_infonce, gathered_infonce
from daer.metrics.retrieval import recall_at_k
from daer.models.clip_text import OpenCLIPTextEncoder
from daer.models.dap import DAPConfig, DAPPool, category_score, group_layout, level_tokens, pyramid
from daer.models.haf import HAFConfig, HierarchicalAttentionFusion
from daer.models.uni3d_point import Uni3DConfig, Uni3DPointEncoder
from daer.paths import REPO
from daer.utils.geometry import cluster_pool


@dataclass
class DAERConfig:
    embed_dim: int = 1024
    text_encoder: str = "openclip"               # OpenCLIP text tower (the only text tower of this code)
    text_encoder_kwargs: Dict[str, Any] = field(default_factory=dict)   # daer.models.clip_text.OpenCLIPTextEncoder
    point_encoder_kind: str = "uni3d"            # Uni3D point tower (the only point tower of this code)
    point_encoder: Dict[str, Any] = field(default_factory=dict)         # daer.models.uni3d_point.Uni3DConfig
    haf_levels: List[List[int]] = field(default_factory=lambda: [[512, 1], [128, 8], [32, 8]])  # (centroids, kNN)
    haf: Dict[str, Any] = field(default_factory=dict)                   # daer.models.haf.HAFConfig
    temperature: float = 0.017817                # initial logit scale = 1 / temperature
    haf_weight: float = 0.5
    distill_weight: float = 1.0                  # mean(1 - cos(fine-tuned CLS, frozen initial CLS))
    lr: float = 1e-4
    weight_decay: float = 0.05
    betas: Sequence[float] = (0.9, 0.98)
    warmup_steps: int = 0
    total_steps: int = 0                         # > 0: cosine decay to 0 at this step after the warm-up
    gather_negatives: bool = True
    dap: Optional[Dict[str, Any]] = None         # daer.models.dap.DAPConfig; None = CLS embedding
    # Keys present in the hparams of the released training runs, accepted so those files load; the model does not
    # read them (the MCTS attention policy and its hybrid reward are configured under ``dap``).
    mcts: Optional[Dict[str, Any]] = None
    mcts_start_step: int = 0
    reward: str = "hybrid"
    reward_alpha: float = 0.5
    reward_kwargs: Dict[str, Any] = field(default_factory=dict)


class DAER(pl.LightningModule):
    def __init__(self, cfg: DAERConfig):
        super().__init__()
        if cfg.point_encoder_kind != "uni3d" or cfg.text_encoder != "openclip":
            raise ValueError("DAER needs point_encoder_kind: uni3d and text_encoder: openclip")
        self.save_hyperparameters(cfg.__dict__)
        self.cfg = cfg
        self.strict_loading = False  # checkpoints only hold the trainable tensors

        self.point_encoder = Uni3DPointEncoder(Uni3DConfig(embed_dim=cfg.embed_dim, **cfg.point_encoder))
        if cfg.distill_weight > 0:
            self.point_encoder.enable_teacher()
        self.text_encoder = OpenCLIPTextEncoder(embed_dim=cfg.embed_dim, **cfg.text_encoder_kwargs)
        self.haf = HierarchicalAttentionFusion(HAFConfig(embed_dim=cfg.embed_dim, n_levels=len(cfg.haf_levels),
                                                         **cfg.haf))
        if cfg.haf_weight == 0:
            for p in self.haf.parameters():
                p.requires_grad = False
        self.logit_scale = nn.Parameter(torch.tensor(1.0 / cfg.temperature).log())

        self.dap_pool = None
        if cfg.dap is not None:
            self.dap_cfg = DAPConfig(**cfg.dap)
            if "teacher" in self.dap_cfg.sources and not hasattr(self.point_encoder, "teacher"):
                self.point_encoder.enable_teacher()
            names, sizes = group_layout(self.dap_cfg.sources, self.point_encoder.cfg.num_group, self.dap_cfg.levels)
            self.dap_pool = DAPPool(self.dap_cfg, cfg.embed_dim, names, sizes)
            # the tower's own CLS embedding is not this model's embedding: paths that embed with the point tower
            # alone check this flag (daer.eval.common.assert_not_dap)
            self.point_encoder.dap_pooled = True
            self._dap_last_search = -1
            self._dap_rs = None          # reward sets (rank 0; built at the first search)

    # ------------------------------------------------------------------ encoders
    def encode_text(self, texts: List[str]) -> Dict[str, torch.Tensor]:
        return self.text_encoder(self.text_encoder.tokenize(texts).to(self.device))

    def encode_points(self, points: torch.Tensor, *, levels: bool = True, pool: bool = True) -> Dict[str, Any]:
        """``points`` (B, N, 6) xyz + rgb (or (B, N, 3): rgb 0.4). ``global`` is the 3D embedding: the CLS embedding,
        or with ``dap`` the DAP pooling under the current calibration (``pool=False`` leaves it to the caller, which
        gets the group values ``dap_U``); ``cls`` is always the CLS embedding; ``levels`` are the HAF point levels."""
        xyz = points[..., :3].contiguous()
        rgb = points[..., 3:6].contiguous() if points.size(-1) >= 6 else torch.full_like(xyz, 0.4)
        dap = self.dap_pool is not None
        teacher = (self.training and self.cfg.distill_weight > 0) or (dap and "teacher" in self.dap_cfg.sources)
        pc = self.point_encoder(xyz, rgb, return_tokens=levels or dap, teacher=teacher)
        cls = F.normalize(pc["global"].float(), dim=-1)
        out: Dict[str, Any] = {"global": cls, "cls": cls}
        if "teacher_global" in pc:
            out["teacher_global"] = F.normalize(pc["teacher_global"].float(), dim=-1)
        if dap:
            out["dap_U"] = self.dap_pool.group_values(self._dap_groups(pc))
            if pool:
                out["global"] = self.dap_pool.mix(out["dap_U"], self.dap_pool.calib)["embed"]
        if levels:
            lv = []
            cur_xyz, cur = pc["center"], pc["tokens"]
            for n_c, k_n in self.cfg.haf_levels:
                if n_c < cur.size(1) or k_n > 1:
                    cur_xyz, cur = cluster_pool(cur_xyz.float(), cur, n_c, k_n)
                lv.append((cur_xyz, cur))
            out["levels"] = lv
        return out

    def _dap_groups(self, pc: Dict[str, torch.Tensor]) -> List[torch.Tensor]:
        """Token groups of the DAP hierarchy in ``group_layout`` order (per source: CLS, patches, coarser levels)."""
        idx = pyramid(pc["center"], self.dap_cfg.levels)
        groups: List[torch.Tensor] = []
        for s in self.dap_cfg.sources:
            glob, tok = (pc["global"], pc["tokens"]) if s == "student" else (pc["teacher_global"], pc["teacher_tokens"])
            groups += [glob[:, None], tok] + level_tokens(tok, idx)
        return groups

    def encode(self, points: torch.Tensor, texts: List[str], pool: bool = True) -> Dict[str, Any]:
        txt = self.encode_text(texts)
        pc = self.encode_points(points, levels=self.cfg.haf_weight > 0 or not self.training, pool=pool)
        out = {"text_global": txt["global"], "point_global": pc["global"], "point_cls": pc["cls"]}
        for k in ("teacher_global", "dap_U"):
            if k in pc:
                out[k] = pc[k]
        if pc.get("levels") is not None:
            out["fused"] = self.haf(text_tokens=txt["tokens"], point_levels=pc["levels"], text_mask=txt["mask"])["fused"]
        return out

    # ------------------------------------------------------------------ loss
    def _step(self, batch) -> Dict[str, Any]:
        search = self._dap_search_due()
        feats = self.encode(batch["points"], batch["text"], pool=not search)
        if search:
            self._dap_search(feats)
            feats["point_global"] = self.dap_pool.mix(feats["dap_U"], self.dap_pool.calib)["embed"]
        logit_scale = self.logit_scale.exp().clamp(max=100.0)
        if self.cfg.gather_negatives and self.training:
            infonce = gathered_infonce
        else:
            infonce = lambda a, b, s: bidirectional_infonce(a, b, logit_scale=s)  # noqa: E731
        loss_main = infonce(feats["point_global"], feats["text_global"], logit_scale)
        loss = loss_main
        loss_haf = torch.zeros((), device=loss_main.device)
        if self.cfg.haf_weight > 0 and "fused" in feats:
            loss_haf = infonce(feats["fused"], feats["text_global"], logit_scale)
            loss = loss + self.cfg.haf_weight * loss_haf
        loss_distill = torch.zeros((), device=loss_main.device)
        if self.cfg.distill_weight > 0 and "teacher_global" in feats:
            loss_distill = (1 - (feats["point_cls"] * feats["teacher_global"]).sum(-1)).mean()
            loss = loss + self.cfg.distill_weight * loss_distill
        return {"loss": loss, "loss_main": loss_main.detach(), "loss_haf": loss_haf.detach(),
                "loss_distill": loss_distill.detach(), **feats}

    # ------------------------------------------------------------------ MCTS attention policy
    def _dap_search_due(self) -> bool:
        if self.dap_pool is None or not self.training:
            return False
        d, s = self.dap_cfg, self.global_step
        return s >= d.mcts_start_step and s % d.search_every == 0 and s != self._dap_last_search

    @torch.no_grad()
    def _dap_embed_groups(self, points: torch.Tensor) -> List[torch.Tensor]:
        """DAP token groups of the reward-set objects (tower in eval mode, bf16 storage)."""
        enc, was = self.point_encoder, self.point_encoder.training
        enc.eval()
        parts = []
        bs = self.dap_cfg.reward_batch
        for i in range(0, points.size(0), bs):
            p = points[i:i + bs].to(self.device, non_blocking=True)
            pc = enc(p[..., :3].contiguous(), p[..., 3:6].contiguous(), return_tokens=True,
                     teacher="teacher" in self.dap_cfg.sources)
            parts.append([g.to(torch.bfloat16) for g in self._dap_groups(pc)])
        enc.train(was)
        return [torch.cat(gs) for gs in zip(*parts)]

    @torch.no_grad()
    def _dap_reward_sets(self) -> List[Dict[str, Any]]:
        """Reward sets with their class embeddings (built once) and DAP token groups (re-embedded every
        ``reward_refresh`` steps)."""
        from daer.data.reward_sets import build_reward_sets

        d = self.dap_cfg
        if self._dap_rs is None:
            root = d.reward_root or self.trainer.datamodule.dataset_cfg["root"]
            meta = d.reward_meta_dir or str(REPO / "configs" / "uni3d_meta")
            self._dap_rs = []
            for rs in build_reward_sets(d.reward_sets, root, meta, d.reward_per_class, d.seed):
                text = torch.stack([F.normalize(F.normalize(self.encode_text(p)["global"].float(), dim=-1)
                                                .mean(0), dim=-1) for p in rs["class_prompts"]])
                self._dap_rs.append({"name": rs["name"], "points": rs["points"], "text": text,
                                     "target": rs["labels"].to(self.device), "groups": None, "step": None})
        for rs in self._dap_rs:
            if rs["groups"] is None or self.global_step - rs["step"] >= d.reward_refresh:
                rs["groups"] = self._dap_embed_groups(rs["points"])
                rs["step"] = self.global_step
        return self._dap_rs

    @torch.no_grad()
    def _dap_evaluator(self, feats: Dict[str, Any]):
        """``evaluate(C) -> (loss, score)`` at the current weights: the InfoNCE loss of the current batch and the
        reward-set score (mean over the reward sets)."""
        d, pool = self.dap_cfg, self.dap_pool
        Ub = feats["dap_U"].detach().float()
        tg = F.normalize(feats["text_global"].detach().float(), dim=-1)
        scale = self.logit_scale.detach().exp().clamp(max=100.0).float()
        sets = []
        for rs in self._dap_reward_sets():
            n = rs["groups"][0].size(0)
            U = torch.cat([pool.group_values([g[i:i + 64] for g in rs["groups"]]).to(torch.bfloat16)
                           for i in range(0, n, 64)])
            sets.append((rs, U))

        def evaluate(state: torch.Tensor):
            st = state.to(self.device, torch.float32)
            loss = float(bidirectional_infonce(pool.mix(Ub, st)["embed"], tg, logit_scale=scale))
            score = sum(float(category_score(pool.mix(U, st)["embed"], rs["text"], rs["target"], metric=d.ext_metric))
                        for rs, U in sets)
            return loss, score / len(sets)

        return evaluate

    @torch.no_grad()
    def _dap_search(self, feats: Dict[str, Any]) -> None:
        """One MCTS search from the current calibration on rank 0; the chosen root action is applied (if its reward
        is positive, with ``accept_positive``) and broadcast. With ``reward_norm: search`` each reward term is divided
        by its spread over the root actions (floored at ``reward_floor``) and clipped to +-2."""
        from daer.mcts.attention import ActionSpace, AttnMCTSConfig, search

        self._dap_last_search = self.global_step
        d, calib = self.dap_cfg, self.dap_pool.calib
        ddp = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
        new = calib.detach().clone()
        if not ddp or dist.get_rank() == 0:
            mcfg = AttnMCTSConfig(**d.mcts)
            space = ActionSpace(tuple(calib.shape), mcfg, self.dap_pool.group_names)
            rng = np.random.default_rng([d.seed, self.global_step])
            root = calib.detach().float().cpu()
            clip = lambda s: s.clamp(-mcfg.max_abs, mcfg.max_abs)  # noqa: E731
            self._dap_reward_sets()            # (re-)embed the reward sets under the training autocast (bf16)
            with torch.autocast(self.device.type, enabled=False):
                evaluate = self._dap_evaluator(feats)
                loss0, score0 = evaluate(root)
                di, de = [], []
                for a in space.node_actions(rng)[1:]:
                    l, s = evaluate(clip(root + a))
                    di.append(loss0 - l)
                    de.append(s - score0)
                s_int, s_ext = 1.0, 1.0
                if d.reward_norm == "search":
                    s_int = max(float(np.std(di)), d.reward_floor[0])
                    s_ext = max(float(np.std(de)), d.reward_floor[1])

                def reward(state: torch.Tensor) -> float:
                    l, s = evaluate(state)
                    ri, re = (loss0 - l) / s_int, (s - score0) / s_ext
                    if d.reward_norm == "search":
                        ri, re = float(np.clip(ri, -2, 2)), float(np.clip(re, -2, 2))
                    return d.alpha * ri + (1 - d.alpha) * re

                res = search(root, reward, space, rng)
                cand = clip(root + res["action"])
                r_cand = reward(cand)
                accept = res["index"] != 0 and (r_cand > 0 or not d.accept_positive)
                if accept:
                    new = cand.to(calib)
                loss1, score1 = evaluate(new)
            mass = self.dap_pool.mass(new).mean(0).cpu().tolist()
            stats = {"loss_root": loss0, "score_root": score0, "loss_gain": loss0 - loss1, "score_gain": score1 - score0,
                     "spread_int": float(np.std(di)), "spread_ext": float(np.std(de)),
                     "corr_int_ext": float(np.corrcoef(di, de)[0, 1]) if np.std(di) > 0 and np.std(de) > 0 else 0.0,
                     "best_index": float(res["index"]), "accepted": float(accept), "reward_chosen": r_cand,
                     "visit_share": max(res["visits"]) / max(1, sum(res["visits"])),
                     "calib_absmean": float(new.abs().mean()), "n_evals": float(res["n_evals"]),
                     "move_abs": float((new.detach().float().cpu() - root).abs().mean())}
            stats |= {f"mass_{n}": m for n, m in zip(self.dap_pool.group_names, mass)}
            for k, v in stats.items():
                self.log(f"dap/{k}", float(v), rank_zero_only=True, batch_size=1)
        if ddp:
            dist.broadcast(new, 0)
        self.dap_pool.calib.copy_(new)

    # ------------------------------------------------------------------ Lightning hooks
    def training_step(self, batch, batch_idx):
        out = self._step(batch)
        bs = batch["points"].size(0)
        self.log("train/loss", out["loss"], prog_bar=True, batch_size=bs, sync_dist=False)
        self.log("train/loss_main", out["loss_main"], batch_size=bs)
        self.log("train/loss_haf", out["loss_haf"], batch_size=bs)
        if self.cfg.distill_weight > 0:
            self.log("train/loss_distill", out["loss_distill"], batch_size=bs)
        self.log("train/logit_scale", self.logit_scale.exp().detach(), batch_size=bs)
        if self.dap_pool is not None:
            with torch.no_grad():
                mass = self.dap_pool.mass(self.dap_pool.calib).mean(0).cpu().tolist()
                calib = self.dap_pool.calib.mean(0).cpu().tolist()
            for name, m, c in zip(self.dap_pool.group_names, mass, calib):
                self.log(f"dap_mass/{name}", m, batch_size=bs)
                self.log(f"dap_calib/{name}", c, batch_size=bs)
        return out["loss"]

    def validation_step(self, batch, batch_idx):
        out = self._step(batch)
        bs = batch["points"].size(0)
        self.log("val/loss", out["loss"], prog_bar=True, batch_size=bs, sync_dist=True)
        self.log("val/R@1", recall_at_k(out["point_global"], out["text_global"], k=1), prog_bar=True,
                 batch_size=bs, sync_dist=True)
        self.log("val/R@5", recall_at_k(out["point_global"], out["text_global"], k=5), batch_size=bs,
                 sync_dist=True)

    # ------------------------------------------------------------------ checkpoints
    def trainable_state_keys(self) -> set:
        """State-dict keys stored in checkpoints: trainable tensors, the logit scale, HAF and the DAP pooling
        (including its calibration buffer ``C``)."""
        keys = {n for n, p in self.named_parameters() if p.requires_grad}
        keys.add("logit_scale")
        keys |= {k for k in self.state_dict() if k.startswith(("haf.", "dap_pool."))}
        return keys

    def on_save_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        keep = self.trainable_state_keys()
        checkpoint["state_dict"] = {k: v for k, v in checkpoint["state_dict"].items() if k in keep}

    def load_trainable(self, path: Union[str, Dict[str, Any]], name: Optional[str] = None) -> None:
        """Load a trimmed checkpoint (path or loaded dict with ``state_dict``) into this model; every stored tensor
        must be consumed."""
        ck = torch.load(path, map_location="cpu", weights_only=False) if isinstance(path, str) else path
        name = name or (path if isinstance(path, str) else "checkpoint")
        sd = ck.get("state_dict", ck)
        _, unexpected = self.load_state_dict(sd, strict=False)
        if unexpected:
            raise RuntimeError(f"unexpected keys in {name}: {unexpected[:10]}")
        lost = [k for k in sd if k not in self.state_dict()]
        if lost:
            raise RuntimeError(f"checkpoint tensors not loaded: {lost[:10]}")

    def configure_optimizers(self):
        decay, no_decay = [], []
        for n, p in self.named_parameters():
            if not p.requires_grad or n.startswith("dap_pool."):
                continue
            (decay if p.ndim >= 2 and "logit_scale" not in n else no_decay).append(p)
        param_groups = [{"params": decay, "weight_decay": self.cfg.weight_decay, "lr": self.cfg.lr},
                        {"params": no_decay, "weight_decay": 0.0, "lr": self.cfg.lr}]
        if self.dap_pool is not None:
            # queries and gate without weight decay; the gate group exists also when the gate is frozen, so the
            # optimizer state of phase 1b resumes in phase 2
            nd = {f"dap_pool.{k}" for k in self.dap_pool.no_decay_names()}
            dap = [(n, p) for n, p in self.named_parameters()
                   if p.requires_grad and n.startswith("dap_pool.") and n != "dap_pool.gate"]
            param_groups += [{"params": [p for n, p in dap if p.ndim >= 2 and n not in nd],
                              "weight_decay": self.cfg.weight_decay, "lr": self.dap_cfg.lr},
                             {"params": [p for n, p in dap if not (p.ndim >= 2 and n not in nd)],
                              "weight_decay": 0.0, "lr": self.dap_cfg.lr},
                             {"params": [self.dap_pool.gate], "weight_decay": 0.0, "lr": self.dap_cfg.gate_lr}]
        opt = torch.optim.AdamW([g for g in param_groups if g["params"]], lr=self.cfg.lr, betas=tuple(self.cfg.betas))
        if self.cfg.warmup_steps <= 0 and self.cfg.total_steps <= 0:
            return opt
        warm, total = self.cfg.warmup_steps, self.cfg.total_steps

        def lr_lambda(step: int) -> float:
            if warm > 0 and step < warm:
                return (step + 1) / warm
            if total <= 0:
                return 1.0
            frac = min(1.0, (step - warm) / max(1, total - warm))
            return 0.5 * (1.0 + math.cos(math.pi * frac))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step"}}
