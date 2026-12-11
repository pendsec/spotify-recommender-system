"""Content-based retrieval in audio-feature space."""

from __future__ import annotations

from typing import Literal

import numpy as np

from spotify_recsys.candidates.base import CandidateGenerator
from spotify_recsys.catalog import Catalog


class ContentKNNGenerator(CandidateGenerator):
    """Nearest neighbours of the playlist centroid in standardized audio-feature space.

    Known limitation: a playlist that mixes two styles has a centroid between them, close to
    neither. The per-strategy eval breakdown (single vs. multi genre) shows this.
    """

    name = "content_knn"

    def __init__(self, metric: Literal["cosine", "euclidean"] = "euclidean"):
        if metric not in ("cosine", "euclidean"):
            raise ValueError(f"metric must be 'cosine' or 'euclidean', got {metric!r}")
        self.metric = metric

    def fit(self, catalog: Catalog) -> ContentKNNGenerator:
        super().fit(catalog)
        x = catalog.features.astype(np.float64)
        self._sq_norms = np.einsum("ij,ij->i", x, x)
        self._unit = x / np.maximum(np.sqrt(self._sq_norms), 1e-12)[:, None]
        return self

    def score_all(self, seed_idx: np.ndarray) -> np.ndarray:
        centroid = self.catalog.features[seed_idx].astype(np.float64).mean(axis=0)
        if self.metric == "cosine":
            return self._unit @ (centroid / max(np.linalg.norm(centroid), 1e-12))
        # Negative squared distance; ||c||^2 is constant per query so it's dropped.
        return 2.0 * (self.catalog.features @ centroid) - self._sq_norms
