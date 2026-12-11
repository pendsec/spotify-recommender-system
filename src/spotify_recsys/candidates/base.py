"""Candidate generation (retrieval) interface.

A generator turns a playlist's seed tracks into a few hundred plausible candidates, cheaply.
Generators are high-recall and independent. Merging and precise ordering happen in ranking.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from spotify_recsys.catalog import Catalog


@dataclass(frozen=True, slots=True)
class Candidate:
    idx: int  # catalog index
    score: float  # generator-specific, not comparable across generators
    rank: int  # 0-based position in this generator's list
    source: str  # generator name


class CandidateGenerator(ABC):
    name: str

    def fit(self, catalog: Catalog) -> CandidateGenerator:
        self.catalog = catalog
        return self

    @abstractmethod
    def score_all(self, seed_idx: np.ndarray) -> np.ndarray:
        """Score every catalog track for this playlist (higher is better; -inf = never)."""

    def generate(self, seed_idx: np.ndarray, k: int, exclude: np.ndarray) -> list[Candidate]:
        """Top-k tracks by `score_all`, skipping tracks where `exclude` is True.

        Brute-force generators only implement `score_all`. An ANN-backed generator would
        override this method instead.
        """
        scores = np.array(self.score_all(seed_idx), dtype=np.float64)
        scores[exclude] = -np.inf
        top = top_k_indices(scores, k)
        return [
            Candidate(idx=int(i), score=float(scores[i]), rank=r, source=self.name)
            for r, i in enumerate(top)
        ]


def top_k_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k largest finite scores, best first (ties broken by lower index)."""
    k = min(k, int(np.isfinite(scores).sum()))
    if k <= 0:
        return np.empty(0, dtype=np.int64)
    part = np.argpartition(-scores, k - 1)[:k]
    return part[np.lexsort((part, -scores[part]))]
