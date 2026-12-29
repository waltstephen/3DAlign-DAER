#!/usr/bin/env python
"""Train the ERS cross-modal re-ranker on the training objects outside the 1M gallery (split ``ers_pool``).

Every pool object's caption is a query; its K = 32 candidates are the object itself + 31 negatives drawn from the
stage-1 ranking of the caption over the whole pool, stratified by rank (``--neg-strata``: 8 from ranks 1-10, 10 from
11-50, 8 from 51-200, 4 from 201-1000, 1 uniformly random). The stage-1 ranking is the cosine between the caption
embedding (``--pool-texts``, ``scripts/embed_captions.py``) and a cached point embedding of the pool objects
(``--stage1-field``, default ``gd``: ``scripts/cache_tokens.py --head d=<mining checkpoint>``). Only queries whose
object has stage-1 rank <= ``--pos-max-rank`` are trained on. Loss: soft-max cross-entropy over the K candidates of
``rr + fuse * s1`` (re-ranker score + learned weight times the stage-1 score). Text token states come from the frozen
EVA02-E-14-plus tower (bf16, on the fly), point inputs from the token cache. A fixed held-out set of 3,000 pool
queries (never trained on) tracks R@1 / R@5 over the pool, stage 1 vs re-ranked top-64.

``--hub-coef c`` (> 0) trains against the hub-corrected stage 1 of ERS: a fixed half of the pool (seed 777,
``--hub-bank-frac``) is set apart as the caption bank, the other half is the training gallery and query set, every
training object gets its hub offset h(o) (log-sum-exp, scale 56) over the bank captions, negatives are mined by
s1 = cos - c * h(o), and s1 replaces the cosine in the training score. ``--init`` starts from a trained re-ranker file
(same configuration; fresh optimiser and schedule). An interrupted run resumes from ``<out>/state.pt``.

Outputs in ``--out``: ``last.pt`` (re-ranker file, :func:`daer.retrieval.rerank.save_reranker`), ``train_log.jsonl``,
``args.json``, ``state.pt``, ``DONE``. Mining results are cached in ``--mine-dir``. Launch scripts with the
arguments of the two runs: ``configs/ers_reranker_init.sh``, ``configs/ers_reranker.sh``.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from daer.data.packed import PackedPointText
from daer.models.clip_text import OpenCLIPTextEncoder
from daer.paths import env_dir
from daer.retrieval.benchmark import POOL_SPLIT
from daer.retrieval.rerank import (INPUT_FIELDS, CrossModalReranker, RerankConfig, TokenStore, encode_text,
                                   point_inputs, save_reranker)
from daer.retrieval.search import hub_offsets, topk_inner

HUB_BETA = 56.0


def mine(texts: np.ndarray, g1: np.ndarray, m: int, path: Path, dev, offset: np.ndarray = None):
    """Stage-1 top-m of every pool caption over the pool objects (its own object excluded) and the score of its own
    object; score = cosine (+ ``offset``, the per-object term -c * h). Cached npz (idx int32, score / pos fp16)."""
    if path.exists():
        z = np.load(path)
        return z["idx"], z["score"], z["pos"]
    path.parent.mkdir(parents=True, exist_ok=True)
    Q = torch.from_numpy(texts.astype(np.float16)).to(dev)
    G = torch.from_numpy(np.asarray(g1, np.float16)).to(dev)
    off = None if offset is None else torch.from_numpy(offset.astype(np.float32)).to(dev)
    t0 = time.time()
    s, idx = topk_inner(Q, G, m, exclude=torch.arange(len(Q), device=dev), q_chunk=1024, offset=off)
    pos = (Q.float() * G.float()).sum(1) + (0 if off is None else off)
    out = (idx.cpu().numpy().astype(np.int32), s.cpu().numpy().astype(np.float16), pos.cpu().numpy().astype(np.float16))
    np.savez(path, idx=out[0], score=out[1], pos=out[2])
    print(f"[mine] {out[0].shape} in {time.time() - t0:.0f}s -> {path}", flush=True)
    return out


def bank_hub(gal_g: np.ndarray, bank_texts: np.ndarray, path: Path, dev) -> np.ndarray:
    """Hub offsets h(o) of the training-gallery objects over the bank captions (fp16 scores). Cached npz."""
    if path.exists():
        return np.load(path)["h"]
    t0 = time.time()
    h = hub_offsets(torch.from_numpy(np.asarray(gal_g, np.float16)).to(dev),
                    torch.from_numpy(np.asarray(bank_texts, np.float16)).to(dev), beta=HUB_BETA)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, h=h)
    print(f"[hub] h(o) of {len(h)} objects over a bank of {len(bank_texts)} in {time.time() - t0:.0f}s", flush=True)
    return h


def parse_strata(spec: str):
    """"1-10:8,11-50:10,51-200:8,201-1000:4,rand:1" -> ([(lo, hi, n)] with 0-based [lo, hi), n_random)."""
    strata, n_rand = [], 0
    for part in spec.split(","):
        rng_, n = part.split(":")
        if rng_ == "rand":
            n_rand = int(n)
        else:
            lo, hi = rng_.split("-")
            strata.append((int(lo) - 1, int(hi), int(n)))
    return strata, n_rand


class PoolQueries(Dataset):
    """Item j: (caption, candidate rows [object, negatives...], gathered cache fields) of training query ids[j];
    negatives drawn per (seed, epoch, j)."""

    def __init__(self, ids, shortlist, store: TokenStore, captions, strata, seed: int):
        self.ids, self.sl, self.store, self.caps = ids, shortlist, store, captions
        self.strata, self.n_rand = strata
        self.seed = seed
        self.n = len(store)
        self.epoch = 0

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, j):
        i = int(self.ids[j])
        rng = np.random.default_rng([self.seed, self.epoch, j])
        row = self.sl[i]
        neg = [rng.choice(row[lo:hi], n, replace=False) for lo, hi, n in self.strata]
        r = rng.integers(0, self.n, self.n_rand)
        r[r == i] = (i + 1) % self.n
        idx = np.concatenate([[i]] + neg + [r]).astype(np.int64)
        return self.caps[i], idx, self.store.gather(idx)


def collate(batch):
    caps = [b[0] for b in batch]
    idx = np.stack([b[1] for b in batch])
    out = {f: torch.from_numpy(np.stack([b[2][f] for b in batch])) for f in batch[0][2]}
    return caps, torch.from_numpy(idx), out


@torch.no_grad()
def holdout_eval(model, enc, ids, shortlist, store, caps, s1key, dev, kq: int = 32, K: int = 64, hoff=None):
    """R@1 / R@5 over the pool for held-out queries: stage-1 rank vs the re-ranked stage-1 top-K (the object counts
    only if stage 1 put it in the top-K). ``hoff``: per-object hub term -c * h(o) of s1."""
    model.eval()
    K = min(K, shortlist.shape[1])
    r1 = r1s = r5 = r5s = 0
    for a in range(0, len(ids), kq):
        q = ids[a:a + kq]
        t = encode_text(enc, [caps[i] for i in q], dev)
        cand = shortlist[q, :K].astype(np.int64)            # the shortlist excludes the query's own object
        allc = np.concatenate([np.asarray(q)[:, None], cand], 1).reshape(-1)   # column 0 = own object
        g = store.gather(allc)
        cg = torch.from_numpy(g[s1key].astype(np.float32)).to(dev).view(len(q), K + 1, -1)
        full = (cg * t["global"].float()[:, None]).sum(-1)
        if hoff is not None:
            full = full + hoff[torch.from_numpy(allc).to(dev)].view(len(q), K + 1)
        rank1 = (full[:, 1:] > full[:, :1]).sum(1)                           # 0 = stage-1 top
        r1s += int((rank1 == 0).sum())
        r5s += int((rank1 < 5).sum())
        inK = rank1 < K
        ptok, pctr, pg = point_inputs(g, dev, (len(q), K + 1))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            s = model(t["tokens"], t["mask"], t["global"], ptok, pctr, pg, full)["score"]
        # the object replaces the weakest of the K stage-1 candidates when it is in the top-K
        rr_rank = (s[:, 1:K] > s[:, :1]).sum(1)
        r1 += int(((rr_rank == 0) & inK).sum())
        r5 += int(((rr_rank < 5) & inK).sum())
    model.train()
    n = len(ids)
    return {"stage1_R@1": 100 * r1s / n, "stage1_R@5": 100 * r5s / n, "rr_R@1": 100 * r1 / n, "rr_R@5": 100 * r5 / n}


def main() -> int:
    work = env_dir("DAER_WORK") / "retrieval_1m"
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(env_dir("DAER_DATA") / "corpus"))
    ap.add_argument("--cache", default=str(work / "cache" / POOL_SPLIT), help="token cache prefix of the pool")
    ap.add_argument("--pool-texts", default=str(work / f"{POOL_SPLIT}.texts.npy"))
    ap.add_argument("--weights", default=str(env_dir("DAER_MODELS") / "eva02_e14p" / "open_clip_model.safetensors"))
    ap.add_argument("--stage1-field", default="gd", help="cache field of the point embedding that ranks the pool")
    ap.add_argument("--mine-dir", default=str(work / "mine"))
    ap.add_argument("--mine-m", type=int, default=1000)
    ap.add_argument("--neg-strata", default="1-10:8,11-50:10,51-200:8,201-1000:4,rand:1")
    ap.add_argument("--pos-max-rank", type=int, default=200)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--fuse-init", type=float, default=50.0)
    ap.add_argument("--holdout", type=int, default=3000)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hub-coef", type=float, default=0.0, help="> 0: train against s1 = cos - c * h(o)")
    ap.add_argument("--hub-bank-frac", type=float, default=0.5, help="pool share set apart as the hub caption bank")
    ap.add_argument("--init", default=None, help="re-ranker file to start from (fresh optimiser and schedule)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=1))
    s1key = args.stage1_field
    ds_pool = PackedPointText(args.root, POOL_SPLIT)
    caps = [ds_pool.caption(i) for i in range(len(ds_pool))]
    texts = np.load(args.pool_texts)
    assert len(texts) == len(caps)
    g1 = np.load(f"{args.cache}.{s1key}.npy", mmap_mode="r")
    mine_path = Path(args.mine_dir) / f"{POOL_SPLIT}.{s1key}.top{args.mine_m}.npz"
    gal, hoff = None, None
    if args.hub_coef:
        # bank objects (captions only) vs training gallery / queries: disjoint, fixed split
        perm_b = np.random.default_rng(777).permutation(len(caps))
        nb = int(round(args.hub_bank_frac * len(caps)))
        bank, gal = np.sort(perm_b[:nb]), np.sort(perm_b[nb:])
        tag = f"{POOL_SPLIT}.{s1key}.bank{args.hub_bank_frac:g}.lse{HUB_BETA:g}"
        caps, g1 = [caps[i] for i in gal], np.asarray(g1[gal])
        h = bank_hub(g1, texts[bank], Path(args.mine_dir) / f"{tag}.npz", dev)
        texts = texts[gal]
        hoff = (-args.hub_coef * h).astype(np.float32)
        mine_path = Path(args.mine_dir) / f"{tag}@{args.hub_coef:g}.top{args.mine_m}.npz"
    store = TokenStore(args.cache, gal, fields=tuple(dict.fromkeys(INPUT_FIELDS + (s1key,))))
    n = len(store)
    assert n == len(caps) == len(texts)
    sl, sl_s, pos_s = mine(texts, g1, args.mine_m, mine_path, dev, hoff)
    pos_rank = (sl_s.astype(np.float32) > pos_s.astype(np.float32)[:, None]).sum(1) + 1   # > mine_m: beyond
    hoff_t = None if hoff is None else torch.from_numpy(hoff).to(dev)

    rng = np.random.default_rng(12345)          # fixed hold-out
    perm = rng.permutation(n)
    hold, train_ids = np.sort(perm[: args.holdout]), perm[args.holdout:]
    stats = {f"pos_rank<={r}": float((pos_rank[train_ids] <= r).mean())
             for r in sorted({1, 10, 100, args.mine_m}) if r <= args.mine_m}
    if args.pos_max_rank:
        train_ids = train_ids[pos_rank[train_ids] <= args.pos_max_rank]
    strata = parse_strata(args.neg_strata)
    assert sum(n_ for *_, n_ in strata[0]) + strata[1] == args.k - 1, "strata must sum to k - 1"
    assert max(hi for _, hi, _ in strata[0]) <= args.mine_m
    enc = OpenCLIPTextEncoder(weights=args.weights).to(dev).eval()
    cfg = RerankConfig(d_model=args.d_model, n_layers=args.layers, n_heads=args.heads, dropout=args.dropout,
                       n_point_tok=int(store.mm["tok"].shape[1]), fuse_init=args.fuse_init)
    model = CrossModalReranker(cfg).to(dev)
    if args.init and not (out / "state.pt").exists():
        ck = torch.load(args.init, map_location="cpu", weights_only=False)
        stored = {k: ck["cfg"].get(k) for k in asdict(cfg)}
        assert stored == asdict(cfg), f"--init configuration differs: {stored} vs {asdict(cfg)}"
        model.load_state_dict(ck["state_dict"])
        print(f"[rr] init from {args.init} (step {ck['extra'].get('step')})", flush=True)
    print(f"[rr] params {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M, pool gallery {n}, train "
          f"{len(train_ids)}, hub coef {args.hub_coef:g}, stage-1 own-object ranks {json.dumps(stats)}", flush=True)
    nd = lambda nme, p: p.ndim >= 2 and "pos" not in nme and "type" not in nme  # noqa: E731
    opt = torch.optim.AdamW([{"params": [p for nme, p in model.named_parameters() if nd(nme, p)], "weight_decay": args.wd},
                             {"params": [p for nme, p in model.named_parameters() if not nd(nme, p)], "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (
        1 + math.cos(math.pi * min(1.0, s / args.steps))))
    ds = PoolQueries(train_ids, sl, store, caps, strata, args.seed)
    step = 0
    st_path = out / "state.pt"
    if st_path.exists():
        st = torch.load(st_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        step, ds.epoch = st["step"], st["epoch"] + 1
        print(f"[rr] resumed at step {step}", flush=True)
    log = open(out / "train_log.jsonl", "a")
    t0 = time.time()
    ho = None
    if step == 0:
        ho = holdout_eval(model, enc, hold, sl, store, caps, s1key, dev, hoff=hoff_t)
        print(f"[rr] step 0 holdout {json.dumps(ho)}", flush=True)
        log.write(json.dumps({"step": 0, **ho, **stats}) + "\n")
    while step < args.steps:
        dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=args.workers, collate_fn=collate,
                        drop_last=True, persistent_workers=False, prefetch_factor=4 if args.workers else None,
                        generator=torch.Generator().manual_seed(args.seed + ds.epoch))
        for capt, idx, g in dl:
            t = encode_text(enc, capt, dev)
            ptok, pctr, pg = point_inputs(g, dev)
            c1 = g[s1key].to(dev, non_blocking=True).float()
            s1 = (c1 * t["global"].float()[:, None]).sum(-1)
            if hoff_t is not None:
                s1 = s1 + hoff_t[idx.to(dev, non_blocking=True)]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                o = model(t["tokens"], t["mask"], t["global"], ptok, pctr, pg, s1)
            loss = F.cross_entropy(o["score"], torch.zeros(len(capt), dtype=torch.long, device=dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 100 == 0:
                rec = {"step": step, "loss": float(loss), "acc": float((o["score"].argmax(1) == 0).float().mean()),
                       "stage1_acc": float((s1.argmax(1) == 0).float().mean()), "fuse": float(model.fuse),
                       "gnorm": float(gn), "lr": sched.get_last_lr()[0], "sec": time.time() - t0}
                log.write(json.dumps(rec) + "\n")
                log.flush()
                if step % 500 == 0:
                    print(f"[rr] {json.dumps(rec)}", flush=True)
            if step % args.eval_every == 0 or step == args.steps:
                ho = holdout_eval(model, enc, hold, sl, store, caps, s1key, dev, hoff=hoff_t)
                print(f"[rr] step {step} holdout {json.dumps(ho)}", flush=True)
                log.write(json.dumps({"step": step, **ho}) + "\n")
                log.flush()
                save_reranker(model, str(out / "last.pt"), {"step": step, "args": vars(args), "holdout": ho})
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "step": step, "epoch": ds.epoch}, st_path)
            if step >= args.steps:
                break
        ds.epoch += 1
    save_reranker(model, str(out / "last.pt"), {"step": step, "args": vars(args), "holdout": ho})
    (out / "DONE").write_text(str(step))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
