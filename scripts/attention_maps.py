#!/usr/bin/env python
"""Per-point attention of Uni3D-g and of 3DAlign-DAER on the same Objaverse-LVIS test objects, the data of the
attention maps drawn by ``paper/make_attention_maps.py``.

    python scripts/attention_maps.py [--config configs/daer.yaml] [--ckpt checkpoints/daer.ckpt] \
        [--uni3d $DAER_MODELS/uni3d/uni3d-g/model.pt] [--data-root $DAER_DATA/test_datasets] \
        [--out $DAER_RESULTS/attention_maps.json] [--device cpu] [overrides]

Objects (fixed rule, no model output involved): the first object of each Objaverse-LVIS category key, spoon, mug,
monitor_(computer_equipment), chair and cup in the order of ``objaverse_lvis/lvis_testset.txt``.

Attention per model (forward hooks only read tensors; the embeddings are re-derived and checked):

* ``uni3d_g``: Uni3D-g, CLS -> patch attention of the last (40th) transformer block, mean over heads (post-softmax
  matrix read by a forward hook on the block's attention-dropout module, i.e. timm's non-fused attention path; the
  fused and non-fused paths give the same embedding, checked).
* ``daer_dap``: 3DAlign-DAER token importance of the DAP pooling (``src/daer/models/dap.py``): the embedding is
  ``normalize(sum_{g,i} w_gi normalize(x_gi))`` with ``w_gi = mean_k pi_kg p_kgi`` (within-group attention p times the
  between-group attention pi = softmax(gate + policy calibration)), so ``w_gi`` is the exact weight of token i of
  group g; the re-derived embedding is checked against ``DAER.encode_points``. Coarse-level tokens (FPS + kNN mean of
  8 finer tokens) hand their weight to their members in equal parts down to the 512 patches; the fine-tuned (student)
  and frozen (teacher) groups are summed; the CLS groups (global, no location) are reported as ``dap_shares`` and not
  mapped. The weights depend on the object only, not on a text.
* ``daer_cls``: the fine-tuned point tower of 3DAlign-DAER, the same last-block CLS attention as ``uni3d_g``.

Patch -> point: a point takes the mean weight of the Uni3D patches (512 FPS centres x 64-NN, the tower's own
grouping) that contain it, else the nearest centre's. Output per object: ``--n-out`` points chosen by FPS from the
10,000 input points, xyz + rgb + each model's weights divided by their per-object maximum (3 decimals).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
import torch.nn.functional as F

from daer.config import load_yaml
from daer.data.uni3d_eval import LVISEval
from daer.eval.common import load_model
from daer.eval.zeroshot import META_DIR
from daer.models.dap import pyramid
from daer.models.uni3d_point import Uni3DConfig, Uni3DPointEncoder, square_distance
from daer.paths import env_dir
from daer.utils.geometry import farthest_point_sample

# (panel, Objaverse-LVIS category in configs/uni3d_meta/labels.json["objaverse_lvis_openshape"])
OBJECTS = [("key", "key"), ("spoon", "spoon"), ("mug", "mug"),
           ("computer", "monitor_(computer_equipment) computer_monitor"), ("chair", "chair"), ("cup", "cup")]


class LastBlockAttention:
    """Reads the post-softmax attention matrix ``(B, heads, 1+P, 1+P)`` of a timm Eva block: forward hook on
    ``attn.attn_drop`` (identity at eval) whose input is that matrix in the non-fused path."""

    def __init__(self, block):
        self.attn = block.attn
        self.prob = None
        self.fused_before = getattr(self.attn, "fused_attn", None)
        if self.fused_before is not None:
            self.attn.fused_attn = False
        self.handle = self.attn.attn_drop.register_forward_hook(self._hook)

    def _hook(self, mod, inp, out):
        self.prob = inp[0].detach().float()

    def cls_to_patch(self) -> torch.Tensor:
        assert self.prob is not None, "attention hook did not fire (fused path?)"
        return self.prob[:, :, 0, 1:].mean(1)        # (B, P), head mean; row sums to 1 - CLS->CLS

    def cls_self(self) -> torch.Tensor:
        return self.prob[:, :, 0, 0].mean(1)

    def remove(self) -> None:
        self.handle.remove()
        if self.fused_before is not None:
            self.attn.fused_attn = self.fused_before


@torch.no_grad()
def dap_token_weights(module, pc):
    """Exact token weights of the DAP embedding (one ``(B, n_g)`` tensor per group), the re-derived embedding and the
    between-group attention ``pi`` (n_queries, G)."""
    pool, d = module.dap_pool, module.dap_cfg
    groups = module._dap_groups(pc)
    nq, scale = pool.query.size(0), 1.0 / math.sqrt(pool.query.size(1))
    pi = pool.mass(pool.calib)                                  # (n_q, G) incl. the policy calibration
    weights, emb = [], 0.0
    for g, x in enumerate(groups):
        v = F.normalize(x.float(), dim=-1)
        if x.size(1) == 1 or d.within == "mean":
            p = torch.full((x.size(0), nq, x.size(1)), 1.0 / x.size(1), device=x.device)
        else:
            k = pool.key(pool.key_norm(x.float()))
            p = torch.softmax(torch.einsum("qd,bnd->bqn", pool.query, k).float() * scale, dim=-1)
        w = (pi[:, g].view(1, nq, 1) * p).sum(1) / nq         # (B, n_g)
        weights.append(w)
        emb = emb + torch.einsum("bn,bnd->bd", w, v)
    return weights, F.normalize(emb, dim=-1), pi


def to_patches(weights, names, idx, n_patch: int, levels):
    """Hand coarse-token weights down to the ``n_patch`` patches (equal parts per kNN member), sum over sources;
    CLS groups are skipped."""
    B = weights[0].size(0)
    sizes = [n_patch] + [int(c) for c, _ in levels]
    a = torch.zeros(B, n_patch, device=weights[0].device)
    for name, w in zip(names, weights):
        lvl = name.split("/")[1]
        if lvl == "cls":
            continue
        cur = w
        for l in range(sizes.index(int(lvl[1:])) - 1, -1, -1):
            nidx = idx[l]                                        # (B, sizes[l+1], k) -> level-l tokens
            k = nidx.size(-1)
            down = torch.zeros(B, sizes[l], device=w.device)
            down.scatter_add_(1, nidx.reshape(B, -1), (cur / k).unsqueeze(-1).expand(-1, -1, k).reshape(B, -1))
            cur = down
        a += cur
    return a


def patch_to_points(a: torch.Tensor, center: torch.Tensor, xyz: torch.Tensor, group_size: int) -> torch.Tensor:
    """a (P,), center (P, 3), xyz (N, 3) -> per-point weight (N,): mean over the patches containing the point
    (Uni3D grouping: ``group_size``-NN of each FPS centre), nearest centre for points in no patch."""
    d = square_distance(center[None].float(), xyz[None].float())[0]          # (P, N)
    idx = d.topk(group_size, dim=-1, largest=False, sorted=False).indices      # Uni3D Group
    s = torch.zeros(xyz.size(0), device=a.device)
    c = torch.zeros(xyz.size(0), device=a.device)
    s.index_add_(0, idx.reshape(-1), a.repeat_interleave(group_size))
    c.index_add_(0, idx.reshape(-1), torch.ones(idx.numel(), device=a.device))
    return torch.where(c > 0, s / c.clamp_min(1), a[d.argmin(0)])


def sha256_prefix(path: str, n: int = 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def r3(x) -> list:
    return np.round(np.asarray(x, dtype=np.float64), 3).tolist()


def code_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "daer.yaml"))
    ap.add_argument("--ckpt", default=str(ROOT / "checkpoints" / "daer.ckpt"), help="3DAlign-DAER checkpoint (DAP)")
    ap.add_argument("--uni3d", default=str(env_dir("DAER_MODELS") / "uni3d" / "uni3d-g" / "model.pt"),
                    help="Uni3D-g model.pt")
    ap.add_argument("--data-root", default=str(env_dir("DAER_DATA") / "test_datasets"), help="Uni3D test sets")
    ap.add_argument("--meta-dir", default=str(META_DIR))
    ap.add_argument("--n-out", type=int, default=1024)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--out", default=str(env_dir("DAER_RESULTS") / "attention_maps.json"))
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    dev = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                       else ("cpu" if args.device == "auto" else args.device))
    torch.backends.cuda.matmul.allow_tf32 = False      # exact fp32 for the attention read-out
    torch.backends.cudnn.allow_tf32 = False

    # ---- objects (fixed rule: first object of each category in the test-file order)
    labels = json.load(open(Path(args.meta_dir) / "labels.json"))["objaverse_lvis_openshape"]
    ds = LVISEval(os.path.join(args.data_root, "objaverse_lvis"))
    sel = []
    for slot, cname in OBJECTS:
        cid = labels.index(cname)
        i = next(j for j, it in enumerate(ds.items) if it[0] == cid)
        sel.append((slot, cname, cid, i))
    pts = torch.stack([ds[i][0] for *_, i in sel]).float().to(dev)            # (B, 10000, 6)
    xyz, rgb = pts[..., :3].contiguous(), pts[..., 3:6].contiguous()
    print("objects:", [(s, i, ds.model_id(i)) for s, _, _, i in sel], flush=True)

    # ---- Uni3D-g: last-block CLS attention
    pe = dict(load_yaml(args.config)["model"]["point_encoder"])
    pe["ckpt"] = args.uni3d
    uni = Uni3DPointEncoder(Uni3DConfig(**pe)).to(dev).eval()
    with torch.no_grad():
        g_fused = F.normalize(uni(xyz, rgb, return_tokens=False)["global"].float(), dim=-1)
        hook = LastBlockAttention(uni.visual.blocks[-1])
        out_u = uni(xyz, rgb, return_tokens=False)
        a_uni = hook.cls_to_patch()
        uni_self = hook.cls_self()
        hook.remove()
    center = out_u["center"]
    checks = {"uni3d_hook_vs_fused_cos_min": float((F.normalize(out_u["global"].float(), dim=-1) * g_fused).sum(-1).min())}
    del uni
    print("uni3d done", checks, flush=True)

    # ---- 3DAlign-DAER: DAP token importance (+ fine-tuned tower last-block CLS attention)
    module, cfg = load_model(args.config, args.ckpt, args.overrides, dev)
    with torch.no_grad():
        e_ref = module.encode_points(pts, levels=False)["global"].float()          # evaluated embedding (fused)
        h_s = LastBlockAttention(module.point_encoder.visual.blocks[-1])
        h_t = LastBlockAttention(module.point_encoder.teacher["blocks"][-1])
        pc = module.point_encoder(xyz, rgb, return_tokens=True, teacher=True)
        a_cls = h_s.cls_to_patch()
        a_teacher = h_t.cls_to_patch()
        h_s.remove()
        h_t.remove()
        weights, e_dap, pi = dap_token_weights(module, pc)
        idx = pyramid(pc["center"], module.dap_cfg.levels)
        a_dap = to_patches(weights, module.dap_pool.group_names, idx, pc["center"].size(1), module.dap_cfg.levels)
    checks |= {
        "dap_rederived_vs_encode_points_cos_min": float((e_dap * e_ref).sum(-1).min()),
        "daer_center_equals_uni3d_center": bool(torch.equal(pc["center"], center)),
        "daer_teacher_attn_vs_uni3d_maxabs": float((a_teacher - a_uni).abs().max()),
        "dap_weight_total": float(sum(w.sum(1).mean() for w in weights)),
        "dap_calib_abs_mean": float(module.dap_pool.calib.abs().mean()),
    }
    print("daer done", checks, flush=True)
    assert checks["dap_rederived_vs_encode_points_cos_min"] > 0.9999, checks
    assert checks["uni3d_hook_vs_fused_cos_min"] > 0.9999, checks

    # ---- per object: map to points, FPS subsample, normalise by the per-object max
    objects = []
    gs = int(pe["group_size"])
    for b, (slot, cname, cid, i) in enumerate(sel):
        keep = farthest_point_sample(xyz[b:b + 1].float(), min(args.n_out, xyz.size(1)))[0]
        w = {}
        scale = {}
        for name, a in (("uni3d_g", a_uni[b]), ("daer_dap", a_dap[b]), ("daer_cls", a_cls[b])):
            wp = patch_to_points(a, center[b], xyz[b], gs)[keep]
            scale[name] = {"point_max": float(wp.max()), "patch_max": float(a.max()), "patch_sum": float(a.sum()),
                           "patch_entropy_nats": float(-(a / a.sum() * (a / a.sum()).clamp_min(1e-12).log()).sum())}
            w[name] = r3((wp / wp.max()).cpu().numpy())
        objects.append({
            "slot": slot, "lvis_class": cname, "cid": cid, "test_index": i, "model_id": ds.model_id(i),
            "n_points_model": int(xyz.size(1)), "xyz": r3(xyz[b, keep].cpu().numpy()),
            "rgb": r3(rgb[b, keep].clamp(0, 1).cpu().numpy()), "w": w, "w_scale": scale,
            "uni3d_cls_self_attn": float(uni_self[b]),
            "dap_shares": {n: round(float(wt[b].sum()), 4) for n, wt in zip(module.dap_pool.group_names, weights)},
        })

    res = {
        "item": "attention maps: Uni3D-g vs 3DAlign-DAER",
        "protocol": ("Objaverse-LVIS test objects (Uni3D test_datasets, 10,000 xyz+rgb points, pc_norm); "
                     "first object of each panel category in lvis_testset.txt order; per-point weights / "
                     "per-object max, points = FPS subsample"),
        "selection_rule": "first object of LVIS category c in lvis_testset.txt order, c in "
                          + ", ".join(f"{s}->{c}" for s, c in OBJECTS),
        "models": {
            "uni3d_g": {"desc": "Uni3D-g, last (40th) block CLS->patch attention, head mean",
                        "ckpt": args.uni3d, "sha256_16": sha256_prefix(args.uni3d)},
            "daer_dap": {"desc": "3DAlign-DAER DAP pooling token importance w_gi = mean_q pi_qg p_qgi (policy-"
                                 "calibrated between-group attention x within-group attention), coarse levels handed "
                                 "to patches, student+teacher summed, CLS groups not mapped (see dap_shares); "
                                 "text-independent",
                         "ckpt": args.ckpt, "sha256_16": sha256_prefix(args.ckpt),
                         "group_names": module.dap_pool.group_names,
                         "between_group_mass": r3(pi.mean(0).cpu().numpy())},
            "daer_cls": {"desc": "3DAlign-DAER fine-tuned point tower, last block CLS->patch attention, head mean "
                                 "(same definition as uni3d_g)", "ckpt": args.ckpt},
        },
        "checks": checks,
        "device": str(dev),
        "command": " ".join(sys.argv),
        "code": code_commit(),
        "date": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
        "objects": objects,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, separators=(",", ":")))
    print("wrote", args.out, os.path.getsize(args.out), "bytes", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
