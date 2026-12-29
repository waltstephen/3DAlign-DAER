"""Approximate nearest-neighbour search (FAISS IVF-Flat, FAISS HNSW, DiskANN) on the inner product of
L2-normalised embeddings, optionally plus a per-gallery-row additive offset o(g). Every index searches L2 after the
MIPS-to-L2 transform

    g' = [g, o(g), sqrt(M - |g|^2 - o(g)^2)],   q' = [q, 1, 0],   |q' - g'|^2 = |q|^2 + 1 + M - 2 (<q, g> + o(g)),

so its L2 order is the order of ``<q, g> + o(g)`` (plain cosine with o = 0). Returned rankings are gallery row
indices. Requires ``faiss-cpu`` (IVF, HNSW) and ``diskannpy`` (DiskANN); the retrieval_1m ANN rows use faiss-cpu
1.8.0 and diskannpy 0.7.0 (built against numpy 1.x, so numpy < 2 in that environment).
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np


def mips_to_l2(G: np.ndarray, Q: np.ndarray, offset: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Augmented float32 copies of gallery and queries (module doc)."""
    G = np.asarray(G, np.float32)
    o = np.zeros(len(G), np.float32) if offset is None else np.asarray(offset, np.float32)
    n2 = np.einsum("ij,ij->i", G, G) + o * o
    extra = np.sqrt(np.maximum(n2.max() - n2, 0.0)).astype(np.float32)
    Ga = np.concatenate([G, o[:, None], extra[:, None]], 1)
    Qa = np.concatenate([np.asarray(Q, np.float32), np.ones((len(Q), 1), np.float32),
                         np.zeros((len(Q), 1), np.float32)], 1)
    return np.ascontiguousarray(Ga), np.ascontiguousarray(Qa)


def faiss_ivf(G, Q, k, nlist=4096, nprobe=64, threads=32, seed=0):
    """IVF-Flat: k-means coarse quantiser trained on 64 * nlist gallery rows (fixed seed), nprobe lists searched."""
    import faiss

    faiss.omp_set_num_threads(threads)
    d = G.shape[1]
    t0 = time.time()
    index = faiss.IndexIVFFlat(faiss.IndexFlatL2(d), d, nlist, faiss.METRIC_L2)
    rng = np.random.default_rng(seed)
    index.train(G[np.sort(rng.choice(len(G), min(len(G), 64 * nlist), replace=False))])
    index.add(G)
    build = time.time() - t0
    index.nprobe = nprobe
    t0 = time.time()
    _, idx = index.search(Q, k)
    return idx, build, time.time() - t0, {"nlist": nlist, "nprobe": nprobe}


def faiss_hnsw(G, Q, k, M=32, ef_construction=200, ef_search=256, threads=32):
    import faiss

    faiss.omp_set_num_threads(threads)
    t0 = time.time()
    index = faiss.IndexHNSWFlat(G.shape[1], M, faiss.METRIC_L2)
    index.hnsw.efConstruction = ef_construction
    index.add(G)
    build = time.time() - t0
    index.hnsw.efSearch = max(ef_search, k)
    t0 = time.time()
    _, idx = index.search(Q, k)
    return idx, build, time.time() - t0, {"M": M, "efConstruction": ef_construction, "efSearch": max(ef_search, k)}


def diskann(G, Q, k, workdir, R=64, L_build=100, L_search=256, beam_width=4, search_mem_gb=2.0,
            build_mem_gb=64.0, threads=32):
    """SSD-resident DiskANN (Vamana graph + PQ navigation, full-precision re-ranking from disk) in ``workdir``,
    which is deleted afterwards."""
    import diskannpy as dap

    wd = Path(workdir)
    if wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True)
    t0 = time.time()
    dap.build_disk_index(data=G, distance_metric="l2", index_directory=str(wd), complexity=L_build,
                         graph_degree=R, search_memory_maximum=search_mem_gb, build_memory_maximum=build_mem_gb,
                         num_threads=threads, pq_disk_bytes=0)
    build = time.time() - t0
    index = dap.StaticDiskIndex(index_directory=str(wd), num_threads=threads, num_nodes_to_cache=100000)
    L = max(L_search, k)
    t0 = time.time()
    res = index.batch_search(Q, k_neighbors=k, complexity=L, num_threads=threads, beam_width=beam_width)
    search = time.time() - t0
    idx = np.asarray(res[0] if isinstance(res, tuple) else res.identifiers).astype(np.int64)
    del index
    shutil.rmtree(wd, ignore_errors=True)
    return idx, build, search, {"R": R, "L_build": L_build, "L_search": L, "beam_width": beam_width,
                                "search_memory_gb": search_mem_gb, "pq_disk_bytes": 0}


METHODS = ("ivf", "hnsw", "diskann")


def run_ann(name: str, G: np.ndarray, Q: np.ndarray, k: int, workdir: str, threads: int = 32, **kw):
    """(ranking (nq, k) int64, build seconds, search seconds, parameters) of one method on the cosine ``<q, g>``.
    ``workdir`` holds the DiskANN index files."""
    Ga, Qa = mips_to_l2(G, Q)
    if name == "ivf":
        return faiss_ivf(Ga, Qa, k, threads=threads, **kw)
    if name == "hnsw":
        return faiss_hnsw(Ga, Qa, k, threads=threads, **kw)
    if name == "diskann":
        return diskann(Ga, Qa, k, workdir, threads=threads, **kw)
    raise ValueError(f"unknown ANN method {name!r} (one of {METHODS})")
