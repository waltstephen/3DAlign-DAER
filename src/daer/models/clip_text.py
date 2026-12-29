"""Frozen OpenCLIP text tower (EVA02-E-14-plus, the CLIP text tower Uni3D-g was aligned to).

Only the text tower is built and only its weights are read from the ``open_clip_model.safetensors`` /
``open_clip_pytorch_model.bin`` file, so the image tower is never materialised. ``text_cfg`` overrides fields of the
model's ``text_cfg`` (e.g. width, heads, layers); the CPU tests use it for a small randomly initialised tower with
the same architecture and tokenizer.

``forward`` returns::

    {"tokens": (B, 77, D)   # ln_final(token states) @ text_projection
     "mask":   (B, 77)      # 1 up to and including EOT
     "global": (B, D)}      # L2-normalised EOT embedding (= CLIP text embedding)
"""
from __future__ import annotations

import json
import os
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _load_text_state(path: str) -> dict:
    if path.endswith(".safetensors"):
        from safetensors import safe_open

        out = {}
        with safe_open(path, framework="pt") as f:
            for k in f.keys():
                if k.startswith("text."):
                    out[k[len("text."):]] = f.get_tensor(k)
        return out
    sd = torch.load(path, map_location="cpu", weights_only=False)
    sd = sd.get("state_dict", sd)
    return {k[len("text."):]: v for k, v in sd.items() if k.startswith("text.")}


class OpenCLIPTextEncoder(nn.Module):
    def __init__(self, model_name: str = "EVA02-E-14-plus", weights: Optional[str] = None,
                 embed_dim: int = 1024, dtype: str = "float32", text_cfg: Optional[dict] = None):
        super().__init__()
        import open_clip
        from open_clip.model import CLIPTextCfg, _build_text_tower

        cfg_path = os.path.join(os.path.dirname(open_clip.__file__), "model_configs", f"{model_name}.json")
        with open(cfg_path) as fh:
            cfg = json.load(fh)
        if not cfg.get("custom_text", False):
            raise ValueError(f"{model_name}: only custom_text OpenCLIP configs (text tower under `text.`) are supported")
        if text_cfg is None:
            assert cfg["embed_dim"] == embed_dim, (cfg["embed_dim"], embed_dim)
        tcfg = CLIPTextCfg(**{**cfg["text_cfg"], **(text_cfg or {})})
        self.text = _build_text_tower(embed_dim, tcfg)
        self.text.output_tokens = True
        if weights:
            sd = _load_text_state(weights)
            missing, unexpected = self.text.load_state_dict(sd, strict=False)
            missing = [m for m in missing if m != "attn_mask"]
            if missing or unexpected:
                raise RuntimeError(f"text tower mismatch: missing={missing[:10]} unexpected={unexpected[:10]}")
        self.text.to(getattr(torch, dtype))
        for p in self.text.parameters():
            p.requires_grad = False
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.context_length = tcfg.context_length
        self.embed_dim = embed_dim

    def train(self, mode: bool = True):
        super().train(False)  # frozen tower: never in train mode (no dropout)
        return self

    def tokenize(self, texts: List[str]) -> torch.Tensor:
        return self.tokenizer(texts)

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> dict:
        pooled, tokens = self.text(input_ids)
        proj = self.text.text_projection
        tokens = proj(tokens) if isinstance(proj, nn.Linear) else tokens @ proj
        eot = input_ids.argmax(dim=-1)  # EOT has the largest id in the CLIP BPE vocab
        mask = (torch.arange(input_ids.size(1), device=input_ids.device)[None] <= eot[:, None]).long()
        return {"tokens": tokens.float(), "mask": mask, "global": F.normalize(pooled.float(), dim=-1)}
