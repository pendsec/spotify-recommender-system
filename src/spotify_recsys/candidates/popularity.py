"""Popularity baselines: the floor every learned model has to beat."""

from __future__ import annotations

import numpy as np

from spotify_recsys.candidates.base import CandidateGenerator


class PopularityGenerator(CandidateGenerator):
    """Globally most popular tracks. Ignores the playlist entirely."""

    name = "popularity"

    def score_all(self, seed_idx: np.ndarray) -> np.ndarray:
        return self.catalog.popularity


class GenrePopularityGenerator(CandidateGenerator):
    """Popular tracks from the playlist's genres.

    score = genre_affinity * (1 + popularity), where genre_affinity is the share of seed tracks
    in the track's genre(s). Tracks outside every seed genre are never returned.
    """

    name = "genre_popularity"

    def score_all(self, seed_idx: np.ndarray) -> np.ndarray:
        genres = self.catalog.genre_matrix
        seed_share = np.asarray(genres[seed_idx].mean(axis=0)).ravel()
        affinity = genres @ seed_share
        scores = affinity * (1.0 + self.catalog.popularity)
        scores[affinity == 0] = -np.inf
        return scores
