"""Ranking interface.

A ranker gets the pooled candidates from every generator and assigns each unique track a
final score. The pipeline then sorts and truncates. The ranker can afford per-candidate work
(rich features, a learned model) that would be too slow to run over the whole catalog.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from spotify_recsys.candidates.base import Candidate
from spotify_recsys.catalog import Catalog


class Ranker(ABC):
    def fit(self, catalog: Catalog) -> Ranker:
        self.catalog = catalog
        return self

    @abstractmethod
    def score(self, seed_idx: np.ndarray, candidates: list[Candidate]) -> dict[int, float]:
        """Map each unique candidate catalog index to a final score (higher is better)."""
