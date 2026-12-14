"""Phase 1 heuristic: sound similarity within the playlist's genres, plus a popularity prior."""

from __future__ import annotations

import numpy as np

from spotify_recsys.candidates.base import CandidateGenerator
from spotify_recsys.candidates.content import (
    Aggregate,
    centroid_log_kernel,
    check_aggregate,
    kernel_log_density,
)
from spotify_recsys.catalog import Catalog


class GenreContentGenerator(CandidateGenerator):
    """Score tracks in the seed genres by genre affinity, popularity, and sound.

        score(x) = genre_weight * log(genre_affinity(x))
                 + popularity_weight * log(1 + popularity(x))
                 + log kernel(x, seeds)

    Tracks that share no genre with any seed are never returned. Why this shape (from the EDA):
    audio features alone don't identify the genre (only 13.5% of a track's audio neighbors
    share one), but within a genre they do order tracks by sound. Popularity is nearly
    independent of sound, so it enters as its own term. The weights are tuned on val. Phase 3
    replaces this hand-built formula with a learned ranker.

    aggregate="kde" (default) sums a Gaussian kernel over the seeds, so a playlist that mixes
    styles keeps every mode. "centroid" uses the seed mean, for comparison.
    """

    name = "genre_content"

    def __init__(
        self,
        bandwidth: float = 1.0,
        popularity_weight: float = 1.0,
        genre_weight: float = 1.0,
        aggregate: Aggregate = "kde",
    ):
        check_aggregate(aggregate)
        self.bandwidth = bandwidth
        self.popularity_weight = popularity_weight
        self.genre_weight = genre_weight
        self.aggregate = aggregate

    def fit(self, catalog: Catalog) -> GenreContentGenerator:
        super().fit(catalog)
        self._x = catalog.features.astype(np.float64)
        self._sq_norms = np.einsum("ij,ij->i", self._x, self._x)
        self._log_popularity = np.log1p(catalog.popularity)
        return self

    def score_all(self, seed_idx: np.ndarray) -> np.ndarray:
        affinity = self.catalog.genre_affinity(seed_idx)
        candidates = np.flatnonzero(affinity > 0)
        kernel = kernel_log_density if self.aggregate == "kde" else centroid_log_kernel
        content = kernel(
            self._x[candidates], self._sq_norms[candidates], self._x[seed_idx], self.bandwidth
        )
        scores = np.full(len(self.catalog), -np.inf)
        scores[candidates] = (
            self.genre_weight * np.log(affinity[candidates])
            + self.popularity_weight * self._log_popularity[candidates]
            + content
        )
        return scores
