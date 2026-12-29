"""Build the result tables (zero-shot classification, Text2Shape retrieval, 1M-object text-to-3D retrieval,
few-shot linear probe, ablations) from the evaluation logs in ``$DAER_RESULTS`` (default ``results/``) and write them
as Markdown to ``paper_outputs/tables.md``.

Log layout (written by ``scripts/eval_all.sh``, ``scripts/retrieval_1m.py`` and the ``baselines/`` drivers)::

    <results>/test/<tag>/<bench>/<bench>.json        3DAlign-DAER (tag daer) and Uni3D-g (tag uni3d_g)
    <results>/baselines/<tag>/<bench>/<bench>.json   baselines
    <results>/ablations/<tag>/<bench>/<bench>.json   ablation models

with <bench> in zeroshot / text2shape / retrieval_1m / fewshot. Every cell is read from these files; nothing is
typed in. Best value per column in bold (all values that tie after rounding).

    python paper/make_tables.py [--results results] [--out paper_outputs/tables.md]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ZS_SETS = (("lvis", "Objaverse-LVIS"), ("mn40", "ModelNet40"), ("sonn", "ScanObjectNN"))
SHOTS = (1, 2, 4, 8, 16)

TABLE_ZEROSHOT = [
    ("PointCLIP", "baselines/pointclip"),
    ("ULIP", "baselines/ulip"),
    ("OpenShape-PointBERT", "baselines/openshape_pointbert"),
    ("ULIP-2", "baselines/ulip2"),
    ("Uni3D-B", "baselines/uni3d_b"),
    ("Uni3D-L", "baselines/uni3d_l"),
    ("Uni3D-g", "test/uni3d_g"),
    ("**3DAlign-DAER**", "test/daer"),
]
TABLE_TEXT2SHAPE = [
    ("Text2Shape", "baselines/text2shape"),
    ("Parts2Words", "baselines/parts2words"),
    ("Uni3D-B", "baselines/uni3d_b"),
    ("Uni3D-L", "baselines/uni3d_l"),
    ("Uni3D-g", "test/uni3d_g"),
    ("SCA3D", "baselines/sca3d"),
    ("**3DAlign-DAER**", "test/daer"),
]
TABLE_RETRIEVAL_1M = [
    ("Uni3D-g + KNN", "test/uni3d_g", "knn"),
    ("OpenDlign + KNN", "baselines/opendlign", "knn"),
    ("Uni3D-g + FAISS-IVF", "test/uni3d_g", "ivf"),
    ("Uni3D-g + FAISS-HNSW", "test/uni3d_g", "hnsw"),
    ("Uni3D-g + DiskANN", "test/uni3d_g", "diskann"),
    ("**3DAlign-DAER + ERS**", "test/daer", "ers"),
]
TABLE_ERS = [
    ("3DAlign-DAER + exact KNN", "test/daer", "knn"),
    ("3DAlign-DAER + exact KNN + hubness correction", "test/daer", "hub"),
    ("**3DAlign-DAER + ERS** (+ cross-modal re-ranker)", "test/daer", "ers"),
]
TABLE_FEWSHOT = [
    ("PointCLIP V2", "baselines/pointclip_v2"),
    ("ULIP", "baselines/ulip"),
    ("OpenShape-SparseConv", "baselines/openshape_sparseconv"),
    ("OpenShape-PointBERT", "baselines/openshape_pointbert"),
    ("Uni3D-g", "test/uni3d_g"),
    ("**3DAlign-DAER**", "test/daer"),
]
T2S_COLS = [("S2T", "RR@1"), ("S2T", "RR@5"), ("S2T", "NDCG@5"), ("T2S", "RR@1"), ("T2S", "RR@5"), ("T2S", "NDCG@5")]
POLICY_COLS = [("zs", "lvis"), ("zs", "mn40"), ("t2s", "S2T", "RR@1"), ("t2s", "S2T", "NDCG@5"),
               ("t2s", "T2S", "RR@1"), ("t2s", "T2S", "NDCG@5")]
POLICY_HEAD = ["LVIS top-1", "MN40 top-1", "S2T RR@1", "S2T NDCG@5", "T2S RR@1", "T2S NDCG@5"]
ABL_RETRIEVAL = [
    ("**3DAlign-DAER**", "test/daer"),
    ("w/o MCTS optimisation", "ablations/daer_wo_mcts"),
    ("MCTS (internal reward only)", "ablations/ablation_alpha_1.0"),
    ("MCTS (external reward only)", "ablations/ablation_alpha_0.0"),
    ("MCTS w/ simple fusion (within-group mean)", "ablations/ablation_mean_fusion"),
    ("Direct MCTS training (policy from step 0)", "ablations/ablation_direct_mcts"),
]
ABL_POLICY = [
    ("No optimisation (A_initial)", "ablations/daer_wo_mcts"),
    ("MCTS (epsilon-greedy, full reward)", "ablations/ablation_egreedy"),
    ("MCTS (UCT, internal reward only)", "ablations/ablation_alpha_1.0"),
    ("MCTS (UCT, external reward only)", "ablations/ablation_alpha_0.0"),
    ("**MCTS (UCT, full reward)**", "test/daer"),
]
ABL_REWARD = [
    ("alpha = 0.0 (external reward only)", "ablations/ablation_alpha_0.0"),
    ("alpha = 0.25", "ablations/ablation_alpha_0.25"),
    ("**alpha = 0.5**", "test/daer"),
    ("alpha = 0.75", "ablations/ablation_alpha_0.75"),
    ("alpha = 1.0 (internal reward only)", "ablations/ablation_alpha_1.0"),
    ("External reward: R@1 only", "ablations/ablation_reward_r1"),
    ("External reward: R@5 only", "ablations/ablation_reward_r5"),
    ("**External reward: mean of R@1, R@5, mAP**", "test/daer"),
]


def load(results: Path, path: str, bench: str) -> dict:
    with open(results / path / bench / f"{bench}.json") as f:
        return json.load(f)


def table(head: list[str], rows: list[tuple[str, list[float]]], nd: int) -> str:
    """Markdown table; best value per column bold (every value equal to the best after rounding)."""
    fmt = [[f"{v:.{nd}f}" for v in vals] for _, vals in rows]
    best = [max(float(r[j]) for r in fmt) for j in range(len(head) - 1)]
    out = ["| " + " | ".join(head) + " |", "|---|" + ":-:|" * (len(head) - 1)]
    for (name, _), cells in zip(rows, fmt):
        cells = [f"**{c}**" if float(c) == best[j] else c for j, c in enumerate(cells)]
        out.append("| " + " | ".join([name] + cells) + " |")
    return "\n".join(out)


def zeroshot_row(results, path):
    r = load(results, path, "zeroshot")["results"]
    return [r[s][k] for s, _ in ZS_SETS for k in ("top1", "top3", "top5")]


def t2s_row(results, path):
    r = load(results, path, "text2shape")
    return [r[d][m] for d, m in T2S_COLS]


def r1m_row(results, path, row):
    r = load(results, path, "retrieval_1m")["rows"][row]
    return [r["R@1"], r["R@5"], r["R@10"]]


def fewshot_row(results, path):
    r = load(results, path, "fewshot")["results"]
    return [r[f"{k}-shot"]["mean"] for k in SHOTS]


def policy_row(results, path):
    zs = load(results, path, "zeroshot")["results"]
    t2s = load(results, path, "text2shape")
    return [zs[c[1]]["top1"] if c[0] == "zs" else t2s[c[1]][c[2]] for c in POLICY_COLS]


def build(results: Path) -> str:
    zs_head = ["Method"] + [f"{n} top-{k}" for _, n in ZS_SETS for k in (1, 3, 5)]
    t2s_head = ["Method"] + [f"{d} {m}" for d, m in T2S_COLS]
    r1m_head = ["Method", "R@1", "R@5", "R@10"]
    parts = [
        "# Result tables",
        "",
        "Generated by `paper/make_tables.py` from the evaluation logs in `results/`. Best value per column in bold.",
        "",
        "## Zero-shot 3D classification (top-1 / top-3 / top-5, %)",
        "",
        table(zs_head, [(n, zeroshot_row(results, p)) for n, p in TABLE_ZEROSHOT], 1),
        "",
        "## Text2Shape retrieval (%)",
        "",
        table(t2s_head, [(n, t2s_row(results, p)) for n, p in TABLE_TEXT2SHAPE], 2),
        "",
        "## Text-to-3D retrieval on the 1M-object gallery (%)",
        "",
        table(r1m_head, [(n, r1m_row(results, p, r)) for n, p, r in TABLE_RETRIEVAL_1M], 2),
        "",
        "## ERS stages on the 1M-object gallery (%)",
        "",
        table(r1m_head, [(n, r1m_row(results, p, r)) for n, p, r in TABLE_ERS], 2),
        "",
        "## Few-shot linear probe on Objaverse-LVIS (top-1 %, mean over 10 seeds)",
        "",
        table(["Method"] + [f"{k}-shot" for k in SHOTS], [(n, fewshot_row(results, p)) for n, p in TABLE_FEWSHOT], 1),
        "",
        "## Ablation: attention policy and retrieval quality on Text2Shape (%)",
        "",
        table(t2s_head, [(n, t2s_row(results, p)) for n, p in ABL_RETRIEVAL], 2),
        "",
        "## Ablation: dynamic attention policy (%)",
        "",
        table(["Variant"] + POLICY_HEAD, [(n, policy_row(results, p)) for n, p in ABL_POLICY], 2),
        "",
        "## Ablation: reward (%)",
        "",
        table(["Variant"] + POLICY_HEAD, [(n, policy_row(results, p)) for n, p in ABL_REWARD], 2),
        "",
    ]
    return "\n".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default=os.environ.get("DAER_RESULTS", str(ROOT / "results")))
    ap.add_argument("--out", default=str(ROOT / "paper_outputs" / "tables.md"))
    a = ap.parse_args()
    md = build(Path(a.results))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(md)
    print(md)


if __name__ == "__main__":
    main()
