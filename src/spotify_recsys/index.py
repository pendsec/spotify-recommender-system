"""Nearest-neighbour indexes over track feature vectors (FAISS).

Brute-force retrieval computes a distance to every track for every query. On this 90k-track
catalog that costs a few milliseconds, but it grows linearly with the catalog. An HNSW graph
(Malkov & Yashunin, 2018) answers the same query by walking a small-world graph, at roughly
logarithmic cost and a small loss in recall, which `ef_search` trades against speed. Both kinds
share one interface, so generators and benchmarks can swap them.

Filtered search (`allowed`) has a known failure mode in graph indexes: when only a few vectors
qualify, the walk explores its usual neighbourhood and may find none of them. Below
`brute_force_below` allowed vectors, search is therefore an exact scan of the allowed subset,
which at that size is both exact and fast (vector databases do the same).

Searches run single-threaded by default, so latencies measure one request, not the machine.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Literal

import faiss
import numpy as np
import pandas as pd

IndexKind = Literal["exact", "hnsw"]


class VectorIndex:
    """Exact (flat) or approximate (HNSW) Euclidean nearest-neighbour search."""

    def __init__(
        self,
        kind: IndexKind = "hnsw",
        m: int = 32,
        ef_construction: int = 200,
        ef_search: int = 64,
        brute_force_below: int = 10_000,
        threads: int | None = 1,
    ):
        if kind not in ("exact", "hnsw"):
            raise ValueError(f"kind must be 'exact' or 'hnsw', got {kind!r}")
        self.kind = kind
        self.m = m
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.brute_force_below = brute_force_below
        self.threads = threads
        self._index: faiss.Index | None = None
        self._vectors: np.ndarray | None = None

    def build(self, vectors: np.ndarray) -> VectorIndex:
        if self.threads is not None:
            faiss.omp_set_num_threads(self.threads)
        x = _as_float32(vectors)
        if self.kind == "exact":
            index = faiss.IndexFlatL2(x.shape[1])
        else:
            index = faiss.IndexHNSWFlat(x.shape[1], self.m)
            index.hnsw.efConstruction = self.ef_construction
        index.add(x)
        self._index = index
        self._vectors = x
        return self

    def __len__(self) -> int:
        return 0 if self._index is None else self._index.ntotal

    @property
    def size_bytes(self) -> int:
        return int(faiss.serialize_index(self._require()).nbytes)

    def search(
        self, queries: np.ndarray, k: int, allowed: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Squared L2 distances and ids of each query's k nearest vectors, nearest first.

        `allowed` (boolean mask over the indexed vectors) restricts results to those vectors.
        Rows are padded with id -1 and distance inf when fewer than k vectors qualify.
        """
        index = self._require()
        q = _as_float32(np.atleast_2d(queries))
        k = min(k, len(self))
        if allowed is not None and allowed.sum() < self.brute_force_below:
            return self._scan(q, k, np.flatnonzero(allowed))
        selector = None
        if allowed is not None:
            selector = faiss.IDSelectorBatch(np.flatnonzero(allowed).astype(np.int64))
        if self.kind == "hnsw":
            params = faiss.SearchParametersHNSW(efSearch=max(self.ef_search, k), sel=selector)
        else:
            params = faiss.SearchParameters(sel=selector) if selector is not None else None
        distances, ids = index.search(q, k, params=params)
        distances[ids < 0] = np.inf
        return distances, ids

    def _scan(self, q: np.ndarray, k: int, subset: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Exact search over a subset of the indexed vectors, padded like `search`."""
        distances = np.full((len(q), k), np.inf, dtype=np.float32)
        ids = np.full((len(q), k), -1, dtype=np.int64)
        if len(subset):
            x = self._vectors[subset]
            d2 = (q * q).sum(axis=1)[:, None] + (x * x).sum(axis=1)[None, :] - 2 * q @ x.T
            n = min(k, len(subset))
            order = np.argsort(d2, axis=1, kind="stable")[:, :n]
            distances[:, :n] = np.maximum(np.take_along_axis(d2, order, axis=1), 0.0)
            ids[:, :n] = subset[order]
        return distances, ids

    def _require(self) -> faiss.Index:
        if self._index is None:
            raise RuntimeError("index is empty: call build() first")
        return self._index

    # FAISS indexes are C++ objects: pickle them as bytes, so pipelines can go to worker processes.
    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        if self._index is not None:
            state["_index"] = faiss.serialize_index(self._index)
        return state

    def __setstate__(self, state: dict) -> None:
        if state["_index"] is not None:
            state["_index"] = faiss.deserialize_index(state["_index"])
        self.__dict__.update(state)


def neighbor_recall(
    exact_distances: np.ndarray, approx_distances: np.ndarray, rtol: float = 1e-5
) -> float:
    """Share of the true k nearest neighbours that the approximate search matched.

    Compared by distance, not id: an approximate result counts if it is no farther than the true
    k-th neighbour. Matching ids would count ties as misses, and the catalog has many: 6k tracks
    share their feature vector with another track (re-releases with identical audio).
    """
    kth = exact_distances.max(axis=1, where=np.isfinite(exact_distances), initial=0.0)
    found = (approx_distances <= kth[:, None] * (1 + rtol) + 1e-6) & np.isfinite(approx_distances)
    return float(found.sum() / max(int(np.isfinite(exact_distances).sum()), 1))


def benchmark_index(
    vectors: np.ndarray,
    queries: np.ndarray,
    ks: Sequence[int] = (10, 100),
    ef_searches: Sequence[int] = (16, 32, 64, 128, 256),
    m: int = 32,
) -> pd.DataFrame:
    """Recall vs. exact search, single-query latency, build time, and size, per index setting."""
    exact = VectorIndex("exact").build(vectors)
    truth = {k: exact.search(queries, k)[0] for k in ks}
    rows = [_measure("exact", exact, queries, ks, truth, build_s=0.0)]
    start = time.perf_counter()
    hnsw = VectorIndex("hnsw", m=m).build(vectors)
    build_s = time.perf_counter() - start
    for ef in ef_searches:
        hnsw.ef_search = ef
        rows.append(_measure(f"hnsw ef_search={ef}", hnsw, queries, ks, truth, build_s))
    return pd.DataFrame(rows).set_index("index")


def _measure(label, index, queries, ks, truth, build_s) -> dict:
    row: dict[str, object] = {"index": label}
    for k in ks:
        distances = index.search(queries, k)[0]
        row[f"recall@{k}"] = neighbor_recall(truth[k], distances)
    k = max(ks)
    latencies = []
    for q in queries:  # one query at a time, like a single request
        start = time.perf_counter()
        index.search(q, k)
        latencies.append((time.perf_counter() - start) * 1e3)
    row[f"p50 ms @{k}"] = float(np.percentile(latencies, 50))
    row[f"p95 ms @{k}"] = float(np.percentile(latencies, 95))
    row["build s"] = build_s
    row["size MB"] = index.size_bytes / 1e6
    return row


def _as_float32(x: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x, dtype=np.float32)
