"""Offline recommendation metrics.

Accuracy metrics take a ranked list of recommended IDs and the set of relevant (held-out) IDs,
with binary relevance. IDs can be any hashable (the evaluator passes song IDs).
Beyond-accuracy metrics (coverage, diversity) catch models that score well by recommending the
same few safe tracks to everyone.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Sequence

import numpy as np


def _hits(recommended: Sequence[Hashable], relevant: set[Hashable]) -> int:
    return sum(1 for r in recommended if r in relevant)


def precision_at_k(recommended: Sequence[Hashable], relevant: set[Hashable], k: int) -> float:
    return _hits(recommended[:k], relevant) / k


def recall_at_k(recommended: Sequence[Hashable], relevant: set[Hashable], k: int) -> float:
    return _hits(recommended[:k], relevant) / len(relevant) if relevant else 0.0


def hit_rate_at_k(recommended: Sequence[Hashable], relevant: set[Hashable], k: int) -> float:
    return float(_hits(recommended[:k], relevant) > 0)


def ndcg_at_k(recommended: Sequence[Hashable], relevant: set[Hashable], k: int) -> float:
    dcg = sum(1.0 / np.log2(i + 2) for i, r in enumerate(recommended[:k]) if r in relevant)
    ideal = sum(1.0 / np.log2(i + 2) for i in range(min(len(relevant), k)))
    return float(dcg / ideal) if ideal > 0 else 0.0


def r_precision(recommended: Sequence[Hashable], relevant: set[Hashable]) -> float:
    """Precision at R = |relevant|. One of the RecSys Challenge 2018 playlist metrics."""
    r = len(relevant)
    return _hits(recommended[:r], relevant) / r if r else 0.0


def reciprocal_rank(recommended: Sequence[Hashable], relevant: set[Hashable]) -> float:
    for i, r in enumerate(recommended):
        if r in relevant:
            return 1.0 / (i + 1)
    return 0.0


def catalog_coverage(recommendation_lists: Iterable[Sequence[str]], catalog_size: int) -> float:
    """Fraction of the catalog that appears in at least one recommendation list."""
    seen: set[str] = set()
    for recs in recommendation_lists:
        seen.update(recs)
    return len(seen) / catalog_size


def intra_list_diversity(features: np.ndarray) -> float:
    """Mean pairwise cosine distance between the recommended items' feature vectors."""
    n = len(features)
    if n < 2:
        return 0.0
    unit = features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)
    sims = unit @ unit.T
    return float(1.0 - sims[~np.eye(n, dtype=bool)].mean())


def bootstrap_ci(
    values: Sequence[float] | np.ndarray, level: float = 0.95, n_boot: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """Percentile-bootstrap confidence interval for the mean of per-playlist values.

    To compare two pipelines on the same playlists, pass the per-playlist differences: the
    paired interval is much tighter than two separate ones.
    """
    x = np.asarray(values, dtype=np.float64)
    if x.size == 0:
        raise ValueError("need at least one value")
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, x.size, size=(n_boot, x.size))].mean(axis=1)
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(means, [tail, 100 - tail])
    return float(low), float(high)
