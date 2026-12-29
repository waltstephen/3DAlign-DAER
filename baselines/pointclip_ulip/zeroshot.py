#!/usr/bin/env python
"""Zero-shot classification (Table 1) of PointCLIP, PointCLIP V2 and ULIP (PointBERT) with their official code and
input conventions, and their Objaverse-LVIS features for the few-shot probe.

    python baselines/pointclip_ulip/zeroshot.py --model pointclip|pointclip_v2|ulip --repo <official clone> \
        [--ckpt <ULIP checkpoint_pointbert.pt>] --data-root $DAER_DATA/test_datasets --clip-cache <dir> \
        --out-dir $DAER_RESULTS/baselines/<model>/zeroshot --emb-dir <dir>

The encoders are the official modules of each repository, imported unmodified (compiled CUDA extensions replaced by
``shims.py``):

* PointCLIP (ZrrSkywalker/PointCLIP, ``scripts/zeroshot.sh``, ``CFG=rn50``): CLIP RN50, ``PCViews`` 6 depth maps
  (``trainers/mv_utils_zs.py``) upsampled to 224, uniform view weights, prompt ``point cloud depth map of a {}.``;
* PointCLIP V2 (yangyangyang127/PointCLIP_V2 ``zeroshot_cls``, ``CFG=vit_b16``): CLIP ViT-B/16,
  ``Realistic_Projection`` 10 views, the released view weights and LLM prompts of ``trainers/best_param.py``
  (ModelNet40 / ScanObjectNN; Objaverse-LVIS: the ModelNet40 view weights and the Uni3D prompt ensemble);
* ULIP (salesforce/ULIP, ``scripts/test_pointbert.sh``): PointBERT + SLIP text tower of ``checkpoint_pointbert.pt``,
  8,192 points by farthest-point sampling from a random start + ``pc_normalize``, prompts = ULIP's
  ``templates.json['modelnet40_64']`` x class names (= the Uni3D prompt ensemble).

PointCLIP / V2 take 1,024 points (official loader ``[:1024]`` of 2,048-point files; a seeded random 1,024 subset of
the 10,000-point files). The zero-shot embedding is the view-weighted sum of the L2-normalised view features
(PointCLIP / V2) or the projected point embedding (ULIP). Few-shot feature (``<emb-dir>/lvis.npy``): the
concatenated L2-normalised view features (input of the PointCLIP inter-view adapter) or the ULIP point embedding.
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import sys
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[1] / "src")]

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import shims
from daer.data.uni3d_eval import SCANOBJNN_CATS, build_eval_dataset
from daer.eval.zeroshot import LABEL_KEYS, META_DIR, PROMPT
from result_files import git_head, sha256, write_zeroshot, zeroshot_set

DEV = torch.device("cuda")


def load_file_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pc_normalize(pc: torch.Tensor) -> torch.Tensor:
    """ULIP ``pc_normalize`` (centroid, max norm), batched: (B, N, 3)."""
    pc = pc - pc.mean(1, keepdim=True)
    return pc / pc.norm(dim=-1).amax(1).clamp_min(1e-6)[:, None, None]


def fps_random_start(xyz: torch.Tensor, n: int, start: torch.Tensor) -> torch.Tensor:
    """ULIP ``farthest_point_sample`` (greedy FPS from a given first point), batched -> (B, n, 3)."""
    B, N, _ = xyz.shape
    idx = torch.zeros(B, n, dtype=torch.long, device=xyz.device)
    dist = torch.full((B, N), 1e10, device=xyz.device)
    far = start.to(xyz.device)
    ar = torch.arange(B, device=xyz.device)
    for i in range(n):
        idx[:, i] = far
        dist = torch.minimum(dist, ((xyz - xyz[ar, far].unsqueeze(1)) ** 2).sum(-1))
        far = dist.argmax(-1)
    return xyz.gather(1, idx.unsqueeze(-1).expand(-1, -1, 3))


class CLIPProjection:
    """PointCLIP / PointCLIP V2 multi-view CLIP encoder from the official code."""

    def __init__(self, model: str, repo: Path, clip_cache: str):
        self.model = model
        base = repo if model == "pointclip" else repo / "zeroshot_cls"
        shims.install()
        sys.path.insert(0, str(base))
        from clip import clip  # the vendored OpenAI CLIP

        self.clip = clip
        self.backbone = "RN50" if model == "pointclip" else "ViT-B/16"
        self.weights_file = clip._download(clip._MODELS[self.backbone], clip_cache)
        jit = torch.jit.load(self.weights_file, map_location="cpu").eval()
        self.clip_model = clip.build_model(jit.state_dict()).to(DEV).eval()
        self.dtype = self.clip_model.dtype
        mv = load_file_module(f"{model}_mv_utils_zs", base / "trainers" / "mv_utils_zs.py")
        if model == "pointclip":
            self.proj = mv.PCViews()
            self.num_views, self.channel = 6, 1024  # configs/trainers/PointCLIP_ZS/rn50.yaml
            self.best = None
        else:
            self.proj = mv.Realistic_Projection()
            self.num_views, self.channel = 10, 512  # configs/trainers/PointCLIPV2_ZS/vit_b16.yaml
            self.best = load_file_module("pcv2_best_param", base / "trainers" / "best_param.py").best_prompt_weight
        self.view_w = torch.ones(self.num_views, device=DEV)

    def set_dataset(self, ds: str) -> dict:
        if self.model == "pointclip":
            self.view_w = torch.ones(self.num_views, device=DEV)
            return {"view_weights": "uniform"}
        key = {"mn40": "modelnet40", "lvis": "modelnet40", "sonn": "scanobjectnn"}[ds]
        w = self.best[f"{key}_vit_b16_test_weights"]
        self.view_w = torch.tensor(w, device=DEV, dtype=torch.float32)
        return {"view_weights": w, "view_weights_source": f"best_param.py {key}_vit_b16_test_weights"}

    @torch.no_grad()
    def images(self, pc: torch.Tensor) -> torch.Tensor:
        img = self.proj.get_img(pc).cuda()
        if self.model == "pointclip":  # PointCLIP_ZS.mv_proj
            img = img.unsqueeze(1).repeat(1, 3, 1, 1)
        return F.interpolate(img, size=(224, 224), mode="bilinear", align_corners=True)

    @torch.no_grad()
    def encode(self, pc: torch.Tensor):
        B = pc.size(0)
        f = self.clip_model.visual(self.images(pc).type(self.dtype))
        f = (f / f.norm(dim=-1, keepdim=True)).float().reshape(B, self.num_views, self.channel)
        head = (f * self.view_w.view(1, -1, 1)).sum(1)  # official logits = sum_v w_v <f_v, t>
        return head, f.reshape(B, -1)

    @torch.no_grad()
    def encode_text(self, texts):
        e = self.clip_model.encode_text(torch.cat([self.clip.tokenize(t) for t in texts]).to(DEV)).float()
        return e / e.norm(dim=-1, keepdim=True)


class ULIP1:
    """ULIP PointBERT (``ULIP_WITH_IMAGE`` text tower + ``PointTransformer``) from the official code."""

    KEEP = {"LayerNorm", "QuickGELU", "ResidualAttentionBlock", "Transformer", "ULIP_WITH_IMAGE"}

    def __init__(self, repo: Path, ckpt: str):
        shims.install()
        sys.path.insert(0, str(repo))
        from easydict import EasyDict
        from models.pointbert.point_encoder import PointTransformer
        from utils.config import cfg_from_yaml_file
        from utils.tokenizer import SimpleTokenizer

        # ULIP_models.py imports training-only modules: execute only the class definitions of the zero-shot path
        src_path = repo / "models" / "ULIP_models.py"
        body = [n for n in ast.parse(src_path.read_text()).body if isinstance(n, ast.ClassDef) and n.name in self.KEEP]
        assert {n.name for n in body} == self.KEEP
        ns = {"torch": torch, "nn": torch.nn, "np": np, "F": F, "OrderedDict": OrderedDict, "EasyDict": EasyDict,
              "Parameter": torch.nn.Parameter}
        exec(compile(ast.Module(body=body, type_ignores=[]), str(src_path), "exec"), ns)
        cfg = cfg_from_yaml_file(str(repo / "models" / "pointbert" / "PointTransformer_8192point.yaml"))
        pe = PointTransformer(cfg.model, args=SimpleNamespace(evaluate_3d=True, npoints=8192))
        # = models.ULIP_models.ULIP_PointBERT(args) without the image tower
        m = ns["ULIP_WITH_IMAGE"](embed_dim=512, vision_width=768, point_encoder=pe, vision_model=torch.nn.Identity(),
                                  context_length=77, vocab_size=49408, transformer_width=512, transformer_heads=8,
                                  transformer_layers=12, pc_feat_dims=768)
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
        sd = {k.replace("module.", ""): v for k, v in sd["state_dict"].items()}
        missing, unexpected = m.load_state_dict(sd, strict=False)
        assert not missing, missing
        assert all(k.startswith("visual.") for k in unexpected), unexpected
        self.m = m.to(DEV).eval()
        self.tok = SimpleTokenizer()

    def set_dataset(self, ds: str) -> dict:
        return {}

    @torch.no_grad()
    def encode(self, pc: torch.Tensor):
        emb = self.m.point_encoder(pc) @ self.m.pc_projection
        return emb, emb

    @torch.no_grad()
    def encode_text(self, texts):
        e = self.m.encode_text(self.tok(texts).to(DEV)).float()
        return e / e.norm(dim=-1, keepdim=True)


class Points(Dataset):
    """xyz of a ``daer.data.uni3d_eval`` test set (centred, unit sphere); PointCLIP / V2: 1,024 of the points."""

    def __init__(self, base, first1024: bool):
        self.base, self.first1024 = base, first1024

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        pts = self.base[i][0][:, :3].float()
        if self.first1024:
            if pts.size(0) == 2048:
                pts = pts[:1024]
            elif pts.size(0) > 1024:
                sel = np.random.default_rng(i).choice(pts.size(0), 1024, replace=False)
                pts = pts[torch.from_numpy(np.sort(sel))]
        return pts, i


def class_prompts(model: str, ds: str, data_root: Path, enc) -> tuple[list, str]:
    """Per-class prompt lists of the model's zero-shot configuration and their description."""
    names = json.load(open(META_DIR / "labels.json"))[LABEL_KEYS[ds]]
    templates = json.load(open(META_DIR / "templates.json"))[PROMPT]
    ensemble = ([[t.format(c) for t in templates] for c in names], f"Uni3D labels.json x templates.json['{PROMPT}']")
    if model == "ulip" or (model == "pointclip_v2" and ds == "lvis"):
        return ensemble
    if ds == "mn40":
        names = [s.strip() for s in open(data_root / "modelnet40" / "modelnet40_shape_names.txt") if s.strip()]
    elif ds == "sonn":
        names = list(SCANOBJNN_CATS)
    if model == "pointclip":
        return [[f"point cloud depth map of a {c.replace('_', ' ')}."] for c in names], \
            "PointCLIP 'point cloud depth map of a {}.'"
    key = {"mn40": "modelnet40", "sonn": "scanobjectnn"}[ds]
    prompts = enc.best[f"{key}_vit_b16_test_prompts"]
    assert len(prompts) == len(names)
    return [[p] for p in prompts], f"best_param.py {key}_vit_b16_test_prompts"


@torch.no_grad()
def text_matrix(enc, prompt_lists) -> np.ndarray:
    out = []
    for texts in prompt_lists:
        e = enc.encode_text(texts).mean(0)
        out.append(e / e.norm())
    return torch.stack(out).cpu().numpy()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["pointclip", "pointclip_v2", "ulip"])
    ap.add_argument("--repo", required=True)
    ap.add_argument("--ckpt", default=None, help="ULIP checkpoint_pointbert.pt")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--datasets", nargs="+", default=["lvis", "mn40", "sonn"])
    ap.add_argument("--clip-cache", required=True, help="download dir of the OpenAI CLIP weights")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--emb-dir", required=True)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    repo, data_root = Path(args.repo), Path(args.data_root)
    if args.model == "ulip":
        enc = ULIP1(repo, args.ckpt)
        meta = {"backbone": "ULIP PointBERT + SLIP text tower", "checkpoint": Path(args.ckpt).name,
                "checkpoint_sha256": sha256(args.ckpt), "points": "8,192 by FPS (random start) + pc_normalize"}
        bs = 32
    else:
        enc = CLIPProjection(args.model, repo, args.clip_cache)
        meta = {"backbone": f"CLIP {enc.backbone}", "checkpoint": enc.clip._MODELS[enc.backbone],
                "checkpoint_sha256": sha256(enc.weights_file), "num_views": enc.num_views, "points": 1024}
        bs = 50 if args.model == "pointclip" else 32
    meta = {"model": args.model, **meta, "code": {"repo": repo.name, "commit": git_head(repo)}, "settings": {}}
    rows = {}
    for name in args.datasets:
        base = build_eval_dataset(name, str(data_root))
        target = base.targets()
        setting = enc.set_dataset(name)
        heads, feats = [], []
        for pts, idx in DataLoader(Points(base, args.model != "ulip"), batch_size=bs, num_workers=args.workers,
                                   pin_memory=True):
            pts = pts.to(DEV, non_blocking=True)
            if args.model == "ulip":
                if pts.size(1) > 8192:
                    start = torch.tensor([np.random.default_rng(int(i)).integers(pts.size(1)) for i in idx])
                    pts = fps_random_start(pts, 8192, start)
                pts = pc_normalize(pts)
            h, x = enc.encode(pts)
            heads.append(h.cpu())
            if name == "lvis":
                feats.append(x.half().cpu())
        prompts, setting["prompts"] = class_prompts(args.model, name, data_root, enc)
        text = torch.from_numpy(text_matrix(enc, prompts)).float()
        metrics, top5 = zeroshot_set(F.normalize(torch.cat(heads).float(), dim=-1) @ text.T, target)
        rows[name] = (metrics, top5, target)
        meta["settings"][name] = setting
        print(name, json.dumps(metrics), flush=True)
        if name == "lvis":
            Path(args.emb_dir).mkdir(parents=True, exist_ok=True)
            np.save(Path(args.emb_dir) / "lvis.npy", torch.cat(feats).numpy())
    write_zeroshot(args.out_dir, rows, meta)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
