import numpy as np
import pytest

from spotify_recsys.evaluation.metrics import (
    bootstrap_ci,
    catalog_coverage,
    hit_rate_at_k,
    intra_list_diversity,
    ndcg_at_k,
    precision_at_k,
    r_precision,
    recall_at_k,
    reciprocal_rank,
)

RECS = ["a", "b", "c", "d"]
RELEVANT = {"b", "d", "x"}


def test_precision_recall_hit_rate():
    assert precision_at_k(RECS, RELEVANT, 2) == 0.5
    assert precision_at_k(RECS[:1], RELEVANT, 10) == 0.0  # short lists still divide by k
    assert recall_at_k(RECS, RELEVANT, 4) == pytest.approx(2 / 3)
    assert recall_at_k(RECS, set(), 4) == 0.0
    assert hit_rate_at_k(RECS, RELEVANT, 1) == 0.0
    assert hit_rate_at_k(RECS, RELEVANT, 2) == 1.0


def test_ndcg():
    dcg = 1 / np.log2(3) + 1 / np.log2(5)  # hits at ranks 2 and 4
    ideal = 1 + 1 / np.log2(3) + 1 / np.log2(4)  # 3 relevant items fill the top 3
    assert ndcg_at_k(RECS, RELEVANT, 4) == pytest.approx(dcg / ideal)
    assert ndcg_at_k(["b", "d", "x"], RELEVANT, 3) == pytest.approx(1.0)
    assert ndcg_at_k(["z"], RELEVANT, 1) == 0.0


def test_r_precision_and_reciprocal_rank():
    assert r_precision(RECS, RELEVANT) == pytest.approx(1 / 3)  # top-3 = a, b, c
    assert reciprocal_rank(RECS, RELEVANT) == 0.5
    assert reciprocal_rank(["z"], RELEVANT) == 0.0


def test_catalog_coverage():
    assert catalog_coverage([["a", "b"], ["b", "c"]], 10) == pytest.approx(0.3)


def test_intra_list_diversity():
    assert intra_list_diversity(np.ones((3, 2))) == pytest.approx(0.0)
    assert intra_list_diversity(np.eye(3)) == pytest.approx(1.0)
    assert intra_list_diversity(np.ones((1, 2))) == 0.0


def test_bootstrap_ci():
    rng = np.random.default_rng(0)
    values = rng.normal(0.3, 0.1, size=1000)
    low, high = bootstrap_ci(values)
    assert low < values.mean() < high
    assert high - low == pytest.approx(2 * 1.96 * 0.1 / np.sqrt(1000), rel=0.15)
    assert bootstrap_ci(np.full(50, 0.2)) == pytest.approx((0.2, 0.2))
    with pytest.raises(ValueError):
        bootstrap_ci([])
