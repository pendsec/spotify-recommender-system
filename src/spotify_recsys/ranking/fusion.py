"""Unsupervised rank fusion: the baseline ranker before any learned model."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from spotify_recsys.candidates.base import Candidate
from spotify_recsys.ranking.base import Ranker


class ReciprocalRankFusionRanker(Ranker):
    """score(track) = sum over sources of weight_s / (k + rank_s(track)), ranks 1-based.

    Merges retrievers whose raw scores are on different scales. With a single source it keeps
    that source's order. Reference: Cormack et al., SIGIR 2009.
    """

    def __init__(self, k: float = 60.0, weights: dict[str, float] | None = None):
        self.k = k
        self.weights = weights or {}

    def score(self, seed_idx: np.ndarray, candidates: list[Candidate]) -> dict[int, float]:
        scores: dict[int, float] = defaultdict(float)
        for c in candidates:
            scores[c.idx] += self.weights.get(c.source, 1.0) / (self.k + c.rank + 1)
        return dict(scores)
