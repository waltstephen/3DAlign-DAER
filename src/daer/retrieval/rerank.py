"""Cross-modal re-ranker of ERS (stage 2) and the point-token cache it reads.

The re-ranker scores one (caption, object) pair with a joint transformer: the caption's token states and global
embedding from the frozen EVA02-E-14-plus text tower attend together with the object's cached point tokens of the
frozen Uni3D-g tower (two levels at the same 64 positions: the final block ``tok`` and trunk block 24 ``tokm``, plus
the Uni3D-g global embedding ``gu``; written by ``scripts/cache_tokens.py``). A linear head on the CLS state gives
the re-ranker score ``rr``; training fuses it with the stage-1 score as ``rr + fuse * s1`` (``fuse`` learned).
"""
from __future__ import annotations

import dataclasses
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

TOKEN_FIELDS = ("tok", "tokm")   # cached point-token levels, concatenated on the channel axis
POINT_GLOBAL = "gu"              # cached Uni3D-g global embedding (point global token)
INPUT_FIELDS = TOKEN_FIELDS + ("ctr", POINT_GLOBAL)   # cache fields read by the re-ranker (ctr = token centres)


class TokenStore:
    """Row -> cached point-token fields of one cache (``<prefix>.<field>.npy`` memmaps). With ``rows`` given, row r
    of the store is row ``rows[r]`` of the cache."""

    def __init__(self, prefix: str, rows: Optional[np.ndarray] = None, fields: Sequence[str] = INPUT_FIELDS):
        self.mm = {f: np.load(f"{prefix}.{f}.npy", mmap_mode="r") for f in fields}
        self.rows = rows
        self.n = len(self.mm[fields[0]]) if rows is None else len(rows)

    def __len__(self) -> int:
        return self.n

    def gather(self, idx: np.ndarray) -> dict:
        r = np.asarray(idx).reshape(-1)
        if self.rows is not None:
            r = self.rows[r]
        order = np.argsort(r, kind="stable")       # sorted reads are friendlier to the page cache
        out = {}
        for f, mm in self.mm.items():
            out[f] = np.empty((len(r),) + mm.shape[1:], mm.dtype)
            out[f][order] = mm[r[order]]
        return out


@dataclass
class RerankConfig:
    d_text: int = 1024
    d_point: int = 1024
    d_model: int = 512
    n_layers: int = 4
    n_heads: int = 8
    ff_mult: int = 4
    dropout: float = 0.1
    max_text: int = 77
    n_point_tok: int = 64
    n_levels: int = len(TOKEN_FIELDS)   # point-token levels per position, combined as sum_l W_l LN(p_l)
    fuse_init: float = 50.0             # initial weight of the stage-1 score in the training score


class CrossModalReranker(nn.Module):
    """Joint text-token / point-token transformer. Input sequence per pair: CLS, caption tokens (+ learned
    positions), caption global, point global, point tokens (sum of the per-level projections + an MLP of the token
    centre). ``forward`` returns ``rr`` (head on the final CLS state) and ``score = rr + fuse * s1``."""

    def __init__(self, cfg: RerankConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.t_in = nn.Sequential(nn.LayerNorm(cfg.d_text), nn.Linear(cfg.d_text, d))
        self.p_in = nn.ModuleList([nn.Sequential(nn.LayerNorm(cfg.d_point), nn.Linear(cfg.d_point, d))
                                   for _ in range(cfg.n_levels)])
        self.p_pos = nn.Sequential(nn.Linear(3, 128), nn.GELU(), nn.Linear(128, d))
        self.t_pos = nn.Parameter(torch.zeros(1, cfg.max_text, d))
        # type embeddings: CLS, caption token, caption global, point token, point global, one unused slot
        self.type_emb = nn.Parameter(torch.zeros(6, d))
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.normal_(self.t_pos, std=0.02)
        nn.init.normal_(self.type_emb, std=0.02)
        nn.init.normal_(self.cls, std=0.02)
        layer = nn.TransformerEncoderLayer(d, cfg.n_heads, cfg.ff_mult * d, cfg.dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.fuse = nn.Parameter(torch.tensor(float(cfg.fuse_init)))

    def _points(self, p_tok: torch.Tensor) -> torch.Tensor:
        dp = self.cfg.d_point
        return sum(f(p_tok[..., l * dp:(l + 1) * dp]) for l, f in enumerate(self.p_in))

    def forward(self, t_tok: torch.Tensor, t_mask: torch.Tensor, t_glob: torch.Tensor, p_tok: torch.Tensor,
                p_ctr: torch.Tensor, p_glob: torch.Tensor, s1: torch.Tensor) -> dict:
        """t_tok (Q, L, Dt), t_mask (Q, L) 1 = valid, t_glob (Q, Dt); p_tok (Q, K, P, n_levels * Dp),
        p_ctr (Q, K, P, 3), p_glob (Q, K, Dp); s1 (Q, K) stage-1 scores of the K candidates of each caption.
        Returns {"score", "rr"}, both (Q, K)."""
        Q, K = s1.shape
        dev = s1.device
        te = self.type_emb
        L = int(t_mask.sum(1).max())
        P = p_tok.size(2)
        t = self.t_in(t_tok[:, :L]) + self.t_pos[:, :L] + te[1]                            # (Q, L, d)
        tg = (self.t_in(t_glob) + te[2]).unsqueeze(1).expand(-1, K, -1).flatten(0, 1)[:, None]
        pg = (self.p_in[0](p_glob.flatten(0, 1)) + te[4])[:, None]
        p = self._points(p_tok.flatten(0, 1)) + self.p_pos(p_ctr.flatten(0, 1)) + te[3]   # (QK, P, d)
        x = torch.cat([self.cls.expand(Q * K, -1, -1) + te[0], t.unsqueeze(1).expand(-1, K, -1, -1).flatten(0, 1),
                       tg, pg, p], 1)
        valid = torch.cat([torch.ones(Q * K, 1, dtype=torch.bool, device=dev),
                           t_mask[:, :L].bool().unsqueeze(1).expand(-1, K, -1).flatten(0, 1),
                           torch.ones(Q * K, 2 + P, dtype=torch.bool, device=dev)], 1)
        h = self.enc(x, src_key_padding_mask=~valid)
        rr = self.head(self.norm(h[:, 0])).squeeze(-1).view(Q, K).float()
        return {"score": rr + self.fuse * s1.float(), "rr": rr}


def point_inputs(g: dict, dev: torch.device, shape=None):
    """Re-ranker point inputs from gathered cache fields (numpy or torch): token levels concatenated on the channel
    axis, centres, point global; ``shape`` (Q, K) reshapes flat gathers. The fp16 cache stays fp16 on GPU (bf16
    autocast) and becomes fp32 on CPU."""
    cat = np.concatenate if isinstance(g[TOKEN_FIELDS[0]], np.ndarray) else torch.cat
    tok = cat([g[f] for f in TOKEN_FIELDS], -1)
    dt = None if dev.type == "cuda" else torch.float32
    tok, ctr, pg = (torch.as_tensor(x).to(dev, dtype=dt, non_blocking=True) for x in (tok, g["ctr"], g[POINT_GLOBAL]))
    if shape is not None:
        tok, ctr, pg = tok.view(*shape, *tok.shape[1:]), ctr.view(*shape, *ctr.shape[1:]), pg.view(*shape, -1)
    return tok, ctr, pg


@torch.no_grad()
def encode_text(enc, texts: List[str], device: torch.device) -> dict:
    """Frozen EVA02-E-14-plus text tower (bf16 on GPU): token states (B, 77, 1024), mask, normalised global."""
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        return enc(enc.tokenize(texts).to(device))


@torch.no_grad()
def rerank_scores(model: CrossModalReranker, enc, store: TokenStore, caps: List[str], cand: np.ndarray,
                  s1: np.ndarray, dev: torch.device, q_batch: int = 16) -> np.ndarray:
    """Re-ranker scores ``rr`` (nq, K) float32 of the candidate rows ``cand`` (nq, K) of every caption, computed in
    batches of ``q_batch`` captions."""
    rr = np.zeros(cand.shape, np.float32)
    for a in range(0, len(cand), q_batch):
        b = slice(a, a + q_batch)
        t = encode_text(enc, caps[b], dev)
        q, k = cand[b].shape
        ptok, pctr, pg = point_inputs(store.gather(cand[b].reshape(-1)), dev, (q, k))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            o = model(t["tokens"], t["mask"], t["global"], ptok, pctr, pg, torch.from_numpy(s1[b]).to(dev))
        rr[b] = o["rr"].float().cpu().numpy()
    return rr


def save_reranker(model: CrossModalReranker, path: str, extra: Optional[dict] = None) -> None:
    """Re-ranker file: {"cfg": RerankConfig as dict, "state_dict", "extra": training step / args / holdout}."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": asdict(model.cfg), "state_dict": model.state_dict(), "extra": extra or {}}, path)


def load_reranker(path: str, device="cpu") -> CrossModalReranker:
    """Model of a re-ranker file (the ``RerankConfig`` keys of its ``cfg``), in eval mode."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    keys = {f.name for f in dataclasses.fields(RerankConfig)}
    m = CrossModalReranker(RerankConfig(**{k: v for k, v in ck["cfg"].items() if k in keys}))
    m.load_state_dict(ck["state_dict"])
    return m.to(device).eval()
