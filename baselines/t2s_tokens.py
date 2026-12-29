"""Text2Shape CSV captions -> Text2Shape vocabulary tokens (input form of the Text2Shape, Parts2Words and SCA3D
text encoders).

These models read captions as word ids of the Text2Shape vocabulary (``shapenet.json``). Text2Shape's tokenizer is
not released, but its output for every caption of ``captions.tablechair.csv`` is: ``shapenet.json["captions"]``
holds, per model, the processed token list of each CSV description (lower-cased, punctuation split, lemmatised, UK ->
US spelling, rare words -> ``UNK``).

``convert`` maps each raw caption to its released processed counterpart: per model, raw rows and processed captions
are matched one-to-one by maximum total word-set Jaccard similarity (Hungarian assignment on ``[a-z0-9]+`` words).
Raw captions without a counterpart (similarity < ``min_sim`` or more raw rows than processed captions) are tokenised
directly: lower-case, ``[a-z0-9]+`` words and single punctuation marks, out-of-vocabulary tokens -> ``UNK``.
"""
from __future__ import annotations

import re
from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment

WORD = re.compile(r"[a-z0-9]+")
SPLIT = re.compile(r"[a-z0-9]+|[^\sa-z0-9]")


def fallback_tokens(text: str, w2i: dict):
    toks = SPLIT.findall(text.lower())
    oov = [t for t in toks if t not in w2i]
    return [t if t in w2i else "UNK" for t in toks], oov


def convert(model_ids, texts, vjs, min_sim: float = 0.1):
    """Token lists (vocabulary words) for raw captions ``texts[i]`` of ``model_ids[i]`` (bare ShapeNet model ids)
    and statistics of both paths."""
    w2i = vjs["word_to_idx"]
    proc = {}
    for c in vjs["captions"]:
        proc.setdefault(c["model"], []).append(c["caption"])
    groups = {}
    for i, m in enumerate(model_ids):
        groups.setdefault(m, []).append(i)
    tokens = [None] * len(texts)
    sims, fb_oov, fb_idx, unk_matched = [], Counter(), [], 0
    for m, idxs in groups.items():
        P = proc.get(m, [])
        if P:
            R = [set(WORD.findall(texts[i].lower())) for i in idxs]
            Q = [set(t for t in p if WORD.fullmatch(t)) for p in P]
            S = np.array([[len(r & q) / max(1, len(r | q)) for q in Q] for r in R])
            for a, b in zip(*linear_sum_assignment(-S)):
                if S[a, b] >= min_sim:
                    toks = [t if t in w2i else "UNK" for t in P[b]]
                    tokens[idxs[a]] = toks
                    sims.append(float(S[a, b]))
                    unk_matched += sum(t == "UNK" for t in toks)
        for i in idxs:
            if tokens[i] is None:
                tokens[i], oov = fallback_tokens(texts[i], w2i)
                fb_oov += Counter(oov)
                fb_idx.append(i)
    sims = np.array(sims) if sims else np.zeros(1)
    stats = {
        "captions": len(texts), "matched_to_released_processed": len(texts) - len(fb_idx),
        "match_jaccard_min": float(sims.min()), "match_jaccard_median": float(np.median(sims)),
        "UNK_tokens_in_matched": unk_matched, "fallback_captions": len(fb_idx),
        "fallback_oov_tokens_to_UNK": int(sum(fb_oov.values())), "min_sim": min_sim,
    }
    return tokens, stats
