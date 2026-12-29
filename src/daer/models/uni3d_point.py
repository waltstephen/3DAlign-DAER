"""Uni3D point-cloud encoder (Zhou et al., ICLR 2024), the 3D tower of 3DAlign-DAER.

Port of ``baaivision/Uni3D/models/point_encoder.py`` that loads the Uni3D ``model.pt`` weights unchanged:

* furthest-point sampling is pure PyTorch (the greedy algorithm of ``pointnet2_ops.furthest_point_sample``: start at
  index 0, repeatedly take the point farthest from the selected set), so no CUDA extension is needed;
* ``forward`` returns the patch tokens and patch centres in addition to the CLS embedding (inputs of HAF and DAP);
* the first ``n_frozen_blocks`` transformer blocks (and the patch embedding) are frozen and run under
  ``torch.no_grad``; the top blocks, the final norms and the output projection are trained;
* :meth:`Uni3DPointEncoder.enable_teacher` keeps a frozen copy of the trained part at its initial weights, run on
  the same frozen lower-block features (distillation target and second DAP token source).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn


def furthest_point_sample(xyz: torch.Tensor, n: int) -> torch.Tensor:
    """``xyz``: (B, N, 3) -> (B, n) long indices (first index is 0)."""
    B, N, _ = xyz.shape
    idx = torch.zeros(B, n, dtype=torch.long, device=xyz.device)
    dist = torch.full((B, N), 1e10, device=xyz.device, dtype=xyz.dtype)
    far = torch.zeros(B, dtype=torch.long, device=xyz.device)
    ar = torch.arange(B, device=xyz.device)
    for i in range(n):
        idx[:, i] = far
        c = xyz[ar, far].unsqueeze(1)
        dist = torch.minimum(dist, ((xyz - c) ** 2).sum(-1))
        far = dist.argmax(-1)
    return idx


def square_distance(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    d = -2 * torch.matmul(src, dst.transpose(1, 2))
    d += (src ** 2).sum(-1, keepdim=True)
    d += (dst ** 2).sum(-1).unsqueeze(1)
    return d


class Group(nn.Module):
    def __init__(self, num_group: int, group_size: int):
        super().__init__()
        self.num_group = num_group
        self.group_size = group_size

    @torch.no_grad()
    def forward(self, xyz: torch.Tensor, color: torch.Tensor):
        B, N, _ = xyz.shape
        cidx = furthest_point_sample(xyz.float(), self.num_group)
        center = xyz.gather(1, cidx.unsqueeze(-1).expand(-1, -1, 3))
        idx = square_distance(center.float(), xyz.float()).topk(self.group_size, dim=-1, largest=False, sorted=False).indices
        flat = (idx + torch.arange(B, device=xyz.device).view(-1, 1, 1) * N).view(-1)
        neigh = xyz.reshape(B * N, -1)[flat].view(B, self.num_group, self.group_size, 3)
        neigh_c = color.reshape(B * N, -1)[flat].view(B, self.num_group, self.group_size, 3)
        neigh = neigh - center.unsqueeze(2)
        return center, torch.cat((neigh, neigh_c), dim=-1)


class PatchEncoder(nn.Module):
    """Uni3D ``Encoder``: mini-PointNet over each (xyz-offset, rgb) patch."""

    def __init__(self, encoder_channel: int):
        super().__init__()
        self.first_conv = nn.Sequential(
            nn.Conv1d(6, 128, 1), nn.BatchNorm1d(128), nn.ReLU(inplace=True), nn.Conv1d(128, 256, 1)
        )
        self.second_conv = nn.Sequential(
            nn.Conv1d(512, 512, 1), nn.BatchNorm1d(512), nn.ReLU(inplace=True), nn.Conv1d(512, encoder_channel, 1)
        )
        self.encoder_channel = encoder_channel

    def forward(self, groups: torch.Tensor) -> torch.Tensor:
        bs, g, n, _ = groups.shape
        x = groups.reshape(bs * g, n, 6).transpose(2, 1)
        f = self.first_conv(x)
        fg = f.max(dim=2, keepdim=True)[0]
        f = torch.cat([fg.expand(-1, -1, n), f], dim=1)
        f = self.second_conv(f)
        return f.max(dim=2)[0].reshape(bs, g, self.encoder_channel)


@dataclass
class Uni3DConfig:
    pc_model: str = "eva_giant_patch14_560"   # timm transformer used by Uni3D-g
    pc_feat_dim: int = 1408
    embed_dim: int = 1024
    pc_encoder_dim: int = 512
    num_group: int = 512
    group_size: int = 64
    ckpt: Optional[str] = None                # Uni3D ``model.pt`` (state dict under ``module``); None = random init
    n_frozen_blocks: int = 32                 # blocks [0, n_frozen) frozen; the rest + norms + projection trained


class Uni3DPointEncoder(nn.Module):
    def __init__(self, cfg: Uni3DConfig):
        super().__init__()
        import timm

        self.cfg = cfg
        self.visual = timm.create_model(cfg.pc_model, pretrained=False, num_classes=0)
        # Uni3D only uses pos_drop / blocks / norm / fc_norm of the timm ViT.
        self.visual.patch_embed = nn.Identity()
        self.visual.pos_embed = None
        self.group_divider = Group(cfg.num_group, cfg.group_size)
        self.encoder = PatchEncoder(cfg.pc_encoder_dim)
        self.encoder2trans = nn.Linear(cfg.pc_encoder_dim, cfg.pc_feat_dim)
        self.trans2embed = nn.Linear(cfg.pc_feat_dim, cfg.embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.pc_feat_dim))
        self.cls_pos = nn.Parameter(torch.randn(1, 1, cfg.pc_feat_dim))
        self.pos_embed = nn.Sequential(nn.Linear(3, 128), nn.GELU(), nn.Linear(128, cfg.pc_feat_dim))
        if cfg.ckpt:
            self.load_uni3d(cfg.ckpt)
        self._apply_freeze()

    # ------------------------------------------------------------------
    def load_uni3d(self, path: str) -> None:
        sd = torch.load(path, map_location="cpu", weights_only=False)
        sd = sd.get("module", sd.get("state_dict", sd))
        out = {}
        for k, v in sd.items():
            k = k[len("module."):] if k.startswith("module.") else k
            if not k.startswith("point_encoder."):
                continue
            k = k[len("point_encoder."):]
            # image-ViT parts that Uni3D never calls (we removed them from the timm model)
            if k.startswith(("visual.patch_embed", "visual.pos_embed", "visual.cls_token", "visual.head")):
                continue
            out[k] = v.float()
        missing, unexpected = self.load_state_dict(out, strict=False)
        # timm keeps buffers / heads we do not use; every Uni3D tensor must be consumed.
        unused = ("visual.head", "visual.patch_embed", "visual.rope", "visual.cls_token", "visual.pos_embed")
        missing = [m for m in missing if not m.startswith(unused)]
        if missing or unexpected:
            raise RuntimeError(f"Uni3D checkpoint mismatch: missing={missing[:10]} unexpected={unexpected[:10]}")

    def _apply_freeze(self) -> None:
        nf = self.cfg.n_frozen_blocks
        for p in self.parameters():
            p.requires_grad = False
        for blk in self.visual.blocks[nf:]:
            for p in blk.parameters():
                p.requires_grad = True
        for m in (self.visual.norm, self.visual.fc_norm, self.trans2embed):
            for p in m.parameters():
                p.requires_grad = True

    def enable_teacher(self) -> None:
        """Keep a frozen copy of the trained part (top blocks, norms, projection) at its current (initial Uni3D)
        weights. ``forward`` then also returns ``teacher_global`` (and ``teacher_tokens``), the outputs of the
        unmodified tower for the same input. The copy is never trainable and is not stored in checkpoints."""
        import copy

        nf = self.cfg.n_frozen_blocks
        self.teacher = nn.ModuleDict({
            "blocks": copy.deepcopy(self.visual.blocks[nf:]), "norm": copy.deepcopy(self.visual.norm),
            "fc_norm": copy.deepcopy(self.visual.fc_norm), "proj": copy.deepcopy(self.trans2embed)})
        for p in self.teacher.parameters():
            p.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        # Frozen part (incl. BatchNorm in the patch encoder) always runs in eval mode.
        self.encoder.eval()
        for blk in self.visual.blocks[: self.cfg.n_frozen_blocks]:
            blk.eval()
        if hasattr(self, "teacher"):
            self.teacher.eval()
        return self

    # ------------------------------------------------------------------
    def _stem(self, xyz: torch.Tensor, rgb: torch.Tensor):
        center, groups = self.group_divider(xyz, rgb)
        tok = self.encoder2trans(self.encoder(groups))
        B = tok.size(0)
        x = torch.cat((self.cls_token.expand(B, -1, -1), tok), dim=1)
        pos = torch.cat((self.cls_pos.expand(B, -1, -1), self.pos_embed(center)), dim=1)
        return center, self.visual.pos_drop(x + pos)

    def forward(self, xyz: torch.Tensor, rgb: torch.Tensor, *, return_tokens: bool = True,
                teacher: Optional[bool] = None) -> Dict[str, torch.Tensor]:
        """``teacher``: also run the frozen copy of the initial top blocks (:meth:`enable_teacher`); default: in
        training only. Returns ``center`` (patch centres), ``global`` (CLS embedding), ``tokens`` (patch tokens in the
        joint space, with ``return_tokens``) and ``teacher_global`` / ``teacher_tokens``."""
        nf = self.cfg.n_frozen_blocks
        with torch.no_grad():
            center, x = self._stem(xyz, rgb)
            for blk in self.visual.blocks[:nf]:
                x = blk(x)
        x = x.detach()
        out: Dict[str, torch.Tensor] = {"center": center}
        if teacher is None:
            teacher = self.training
        if teacher and hasattr(self, "teacher"):
            with torch.no_grad():
                t = x
                for blk in self.teacher["blocks"]:
                    t = blk(t)
                t = self.teacher["fc_norm"](self.teacher["norm"](t))
                out["teacher_global"] = self.teacher["proj"](t[:, 0])
                if return_tokens:
                    out["teacher_tokens"] = self.teacher["proj"](t[:, 1:])
        for blk in self.visual.blocks[nf:]:
            x = blk(x)
        x = self.visual.fc_norm(self.visual.norm(x))
        out["global"] = self.trans2embed(x[:, 0])
        if return_tokens:
            out["tokens"] = self.trans2embed(x[:, 1:])
        return out
