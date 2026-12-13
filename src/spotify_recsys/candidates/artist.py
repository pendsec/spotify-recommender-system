"""Same-artist retrieval: other songs by the artists on the playlist."""

from __future__ import annotations

import numpy as np

from spotify_recsys.candidates.base import CandidateGenerator
from spotify_recsys.catalog import Catalog


class SameArtistGenerator(CandidateGenerator):
    """Tracks that credit any of the seeds' artists.

    score = number of (seed, shared artist) pairs, so artists that appear on several seeds count
    more, plus a small popularity term that only breaks ties. Tracks sharing no artist with the
    seeds are never returned. The EDA found that two songs by the same artist share a genre
    88.5% of the time, against 13.5% for a track's nearest audio neighbors: a precise source,
    but a narrow one, since many artists have few songs in the catalog.
    """

    name = "same_artist"

    def __init__(self, popularity_tiebreak: float = 1e-3):
        self.popularity_tiebreak = popularity_tiebreak

    def fit(self, catalog: Catalog) -> SameArtistGenerator:
        super().fit(catalog)
        self._artists = catalog.artist_matrix
        self._tiebreak = self.popularity_tiebreak * np.log1p(catalog.popularity)
        return self

    def score_all(self, seed_idx: np.ndarray) -> np.ndarray:
        seed_artists = np.asarray(self._artists[seed_idx].sum(axis=0)).ravel()
        overlap = self._artists @ seed_artists
        scores = overlap + self._tiebreak
        scores[overlap == 0] = -np.inf
        return scores
