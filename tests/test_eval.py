"""Evaluation metrics: Text2Shape RR / NDCG / MRR against the TriCoLo reference implementation, the few-shot
fixed-query protocol and zero-shot top-k accuracy."""
import numpy as np
import torch

from daer.eval.fewshot import QUERY_START, fixedq_probe
from daer.eval.text2shape import pr_at_k
from daer.eval.zeroshot import class_names_and_templates, topk_acc


def _tricolo_pr_at_k(indices, sort_indices, labels, n_neighbors, num_embeddings, fit_labels):
    """tricolo/evaluation/eval_retrieval.py::compute_pr_at_k (MIT, 3dlg-hcvc), trimmed to RR/NDCG/MRR."""
    num_correct = np.zeros((num_embeddings, n_neighbors), dtype=np.float32)
    rel_score = np.zeros((num_embeddings, n_neighbors), dtype=np.float32)
    num_relevant = np.bincount(fit_labels)[labels]
    rel_score_ideal = np.zeros((num_embeddings, n_neighbors), dtype=np.float32)
    r_rank = 0
    for i in range(num_embeddings):
        nearest_classes = [fit_labels[x] for x in indices[i]]
        rel_score[i] = np.equal(np.asarray(nearest_classes), labels[i])
        rel_score_ideal[i][0:min(num_relevant[i], n_neighbors)] = 1
        for k in range(n_neighbors):
            num_correct[i, k] = np.sum(np.equal(np.asarray(nearest_classes[0:(k + 1)]), labels[i]))
        all_nearest_classes = [fit_labels[x] for x in sort_indices[i]]
        r_rank += 1 / (all_nearest_classes.index(labels[i]) + 1)
    d = np.log2(np.arange(1, n_neighbors + 1) + 1)
    ndcg = np.cumsum((np.exp2(rel_score) - 1) / d, 1) / np.cumsum((np.exp2(rel_score_ideal) - 1) / d, 1)
    return {"RR": np.sum(num_correct > 0, 0) / num_embeddings, "NDCG": ndcg.sum(0) / num_embeddings,
            "MRR": r_rank / num_embeddings}



def test_text2shape_metrics_match_tricolo_reference():
    rng = np.random.default_rng(0)
    n_shapes = 40
    t_lab = np.repeat(np.arange(n_shapes), rng.integers(2, 7, n_shapes))
    s_lab = np.arange(n_shapes)
    S = rng.normal(size=(n_shapes, 8))
    T = S[t_lab] + 1.5 * rng.normal(size=(len(t_lab), 8))
    sim = torch.from_numpy(T @ S.T)
    for q_lab, g_lab, s in ((t_lab, s_lab, sim), (s_lab, t_lab, sim.T.contiguous())):
        ours = pr_at_k(s, q_lab, g_lab)
        order = np.argsort(-s.numpy(), axis=1, kind="stable")
        ref = _tricolo_pr_at_k(order[:, :5], order, q_lab, 5, len(q_lab), g_lab)
        assert np.isclose(ours["RR@1"], ref["RR"][0] * 100)
        assert np.isclose(ours["RR@5"], ref["RR"][4] * 100)
        assert np.isclose(ours["NDCG@5"], ref["NDCG"][4] * 100)
        assert np.isclose(ours["MRR"], ref["MRR"] * 100)


def test_fewshot_fixed_queries():
    rng = np.random.default_rng(0)
    n = np.array([18, 25, 40, 10, 30])                     # class 3 has < 18 objects and takes no part
    y = np.concatenate([[c] * k for c, k in enumerate(n)]).astype(np.int64)
    x = torch.from_numpy((3 * rng.normal(size=(5, 16))[y] + rng.normal(size=(len(y), 16))).astype(np.float32))
    res = fixedq_probe(x, y, shots=(1, 4), seeds=2)
    for k in ("1-shot", "4-shot"):
        r = res[k]
        assert r["n_classes"] == 4 and len(r["runs"]) == 2 and len(r["wd"]) == 2
        assert r["n_test_last"] == int(sum(m - QUERY_START for m in n if m >= 18))   # same queries for every k
    assert res["4-shot"]["mean"] >= res["1-shot"]["mean"] - 5 and res["4-shot"]["mean"] > 60


def test_zeroshot_topk_and_class_lists():
    logits = torch.tensor([[0.9, 0.5, 0.1, 0.0], [0.1, 0.2, 0.3, 0.4]])
    assert topk_acc(logits, torch.tensor([0, 0]), ks=(1, 3)) == {"top1": 50.0, "top3": 50.0}
    names, templates = class_names_and_templates("mn40")
    assert len(names) == 40 and len(templates) == 64 and all("{}" in t for t in templates)
    assert len(class_names_and_templates("lvis")[0]) == 1156 and len(class_names_and_templates("sonn")[0]) == 15
