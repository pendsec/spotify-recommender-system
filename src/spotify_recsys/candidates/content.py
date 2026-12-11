"""Content-based retrieval in audio-feature space."""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.spatial.distance import pdist
from scipy.special import logsumexp

from spotify_recsys.candidates.base import CandidateGenerator
from spotify_recsys.catalog import Catalog

Aggregate = Literal["centroid", "kde"]
AGGREGATES = ("centroid", "kde")


class ContentKNNGenerator(CandidateGenerator):
    """Tracks that sound like the playlist, searched over the whole catalog.

    aggregate="centroid" (v0) scores by similarity to the mean of the seeds. A playlist that
    mixes two styles has its centroid between them, close to neither. aggregate="kde" scores by
    a Gaussian kernel density over the seeds instead (a soft per-seed kNN), so a track close to
    any group of seeds scores well. See `kernel_log_density` for the bandwidth.
    """

    name = "content_knn"

    def __init__(
        self,
        metric: Literal["cosine", "euclidean"] = "euclidean",
        aggregate: Aggregate = "centroid",
        bandwidth: float = 1.0,
    ):
        if metric not in ("cosine", "euclidean"):
            raise ValueError(f"metric must be 'cosine' or 'euclidean', got {metric!r}")
        check_aggregate(aggregate)
        if aggregate == "kde" and metric != "euclidean":
            raise ValueError("aggregate='kde' uses Euclidean distance; set metric='euclidean'")
        self.metric = metric
        self.aggregate = aggregate
        self.bandwidth = bandwidth

    def fit(self, catalog: Catalog) -> ContentKNNGenerator:
        super().fit(catalog)
        self._x = catalog.features.astype(np.float64)
        self._sq_norms = np.einsum("ij,ij->i", self._x, self._x)
        self._unit = self._x / np.maximum(np.sqrt(self._sq_norms), 1e-12)[:, None]
        return self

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
    return logsumexp(-np.maximum(sq_dist, 0.0) / (2 * h * h), axis=1)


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
