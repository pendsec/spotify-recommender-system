"""Content-based retrieval in audio-feature space."""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.spatial.distance import pdist

from spotify_recsys.candidates.base import Candidate, CandidateGenerator, top_k_indices
from spotify_recsys.catalog import Catalog
from spotify_recsys.index import IndexKind, VectorIndex

Aggregate = Literal["centroid", "kde"]
AGGREGATES = ("centroid", "kde")


class ContentKNNGenerator(CandidateGenerator):
    """Tracks that sound like the playlist, searched over the whole catalog.

    aggregate="centroid" (v0) scores by similarity to the mean of the seeds. A playlist that
    mixes two styles has its centroid between them, close to neither. aggregate="kde" scores by
    a Gaussian kernel density over the seeds instead (a soft per-seed kNN), so a track close to
    any group of seeds scores well. See `kernel_log_density` for the bandwidth.

    index="exact" scores every track (brute force). index="hnsw" retrieves a shortlist from a
    FAISS HNSW index, the nearest `neighbors_per_seed` tracks of each seed (kde) or of the
    centroid, and scores only that shortlist exactly. It is approximate in two ways: HNSW can
    miss true neighbours, and a track outside every shortlist is never scored.
    """

    name = "content_knn"

    def __init__(
        self,
        metric: Literal["cosine", "euclidean"] = "euclidean",
        aggregate: Aggregate = "centroid",
        bandwidth: float = 1.0,
        index: IndexKind = "exact",
        neighbors_per_seed: int = 100,
        ef_search: int = 64,
        hnsw_m: int = 32,
    ):
        if metric not in ("cosine", "euclidean"):
            raise ValueError(f"metric must be 'cosine' or 'euclidean', got {metric!r}")
        check_aggregate(aggregate)
        if aggregate == "kde" and metric != "euclidean":
            raise ValueError("aggregate='kde' uses Euclidean distance; set metric='euclidean'")
        if index != "exact" and metric != "euclidean":
            raise ValueError("index='hnsw' searches by Euclidean distance; set metric='euclidean'")
        self.metric = metric
        self.aggregate = aggregate
        self.bandwidth = bandwidth
        self.index = index
        self.neighbors_per_seed = neighbors_per_seed
        self.ef_search = ef_search
        self.hnsw_m = hnsw_m

    def fit(self, catalog: Catalog) -> ContentKNNGenerator:
        super().fit(catalog)
        self._x = catalog.features.astype(np.float64)
        self._sq_norms = np.einsum("ij,ij->i", self._x, self._x)
        self._unit = self._x / np.maximum(np.sqrt(self._sq_norms), 1e-12)[:, None]
        if self.index != "exact":
            self._index = VectorIndex(self.index, m=self.hnsw_m, ef_search=self.ef_search)
            self._index.build(self._x)
        return self

    def generate(self, seed_idx: np.ndarray, k: int, exclude: np.ndarray) -> list[Candidate]:
        if self.index == "exact":
            return super().generate(seed_idx, k, exclude)
        seeds = self._x[seed_idx]
        if self.aggregate == "kde":
            queries, per_query = seeds, self.neighbors_per_seed
        else:
            queries, per_query = seeds.mean(axis=0, keepdims=True), k
        # Over-fetch by the number of excluded tracks, which may sit among the nearest.
        _, ids = self._index.search(queries, per_query + int(exclude.sum()))
        shortlist = np.unique(ids[ids >= 0])
        shortlist = shortlist[~exclude[shortlist]]
        scores = self._score(shortlist, seeds)
        top = top_k_indices(scores, k)
        return [
            Candidate(idx=int(shortlist[i]), score=float(scores[i]), rank=r, source=self.name)
            for r, i in enumerate(top)
        ]

    def _score(self, tracks: np.ndarray, seeds: np.ndarray) -> np.ndarray:
        """Exact scores for a subset of tracks, as `score_all` would give them."""
        if self.aggregate == "kde":
            return kernel_log_density(
                self._x[tracks], self._sq_norms[tracks], seeds, self.bandwidth
            )
        return 2.0 * (self._x[tracks] @ seeds.mean(axis=0)) - self._sq_norms[tracks]

    def score_all(self, seed_idx: np.ndarray) -> np.ndarray:
        seeds = self._x[seed_idx]
        if self.aggregate == "kde":
            return kernel_log_density(self._x, self._sq_norms, seeds, self.bandwidth)
        centroid = seeds.mean(axis=0)
        if self.metric == "cosine":
            return self._unit @ (centroid / max(np.linalg.norm(centroid), 1e-12))
        # Negative squared distance; ||c||^2 is constant per query so it's dropped.
        return 2.0 * (self._x @ centroid) - self._sq_norms


def seed_bandwidth(seeds: np.ndarray, multiplier: float) -> float:
    """Kernel width: `multiplier` times the median pairwise distance between the seeds.

    This is the median heuristic. It adapts the width to the feature space (engineered
    features have different scales) and to how spread out each playlist is. With fewer than
    two distinct seeds it falls back to `multiplier` itself.
    """
    distances = pdist(seeds) if len(seeds) > 1 else np.empty(0)
    median = float(np.median(distances)) if distances.size else 0.0
    return multiplier * (median if median > 0 else 1.0)


def kernel_log_density(
    x: np.ndarray, x_sq_norms: np.ndarray, seeds: np.ndarray, bandwidth: float
) -> np.ndarray:
    """Log of the summed Gaussian kernel between each row of `x` and the seeds.

    Equal to the log kernel density up to a per-playlist constant, which doesn't change any
    ranking. Computed with logsumexp, so far-away tracks don't underflow to -inf.
    """
    h = seed_bandwidth(seeds, bandwidth)
    sq_dist = x_sq_norms[:, None] + np.einsum("ij,ij->i", seeds, seeds)[None, :] - 2 * x @ seeds.T
    return logsumexp_rows(-np.maximum(sq_dist, 0.0) / (2 * h * h))


def logsumexp_rows(a: np.ndarray) -> np.ndarray:
    """log(sum(exp(a), axis=1)) for finite input, computed stably.

    Plain NumPy: scipy.special.logsumexp gives the same result, but its array-API dispatch made it
    most of the per-playlist cost of kernel scoring.
    """
    peak = a.max(axis=1)
    return np.log(np.exp(a - peak[:, None]).sum(axis=1)) + peak


def centroid_log_kernel(
    x: np.ndarray, x_sq_norms: np.ndarray, seeds: np.ndarray, bandwidth: float
) -> np.ndarray:
    """Log Gaussian kernel to the seed centroid, with the same bandwidth rule as the KDE."""
    h = seed_bandwidth(seeds, bandwidth)
    centroid = seeds.mean(axis=0)
    sq_dist = x_sq_norms - 2 * x @ centroid + centroid @ centroid
    return -np.maximum(sq_dist, 0.0) / (2 * h * h)


def check_aggregate(aggregate: str) -> None:
    if aggregate not in AGGREGATES:
        raise ValueError(f"aggregate must be one of {AGGREGATES}, got {aggregate!r}")
