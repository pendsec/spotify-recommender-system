import numpy as np
import pytest
from conftest import seed_indices

from spotify_recsys.candidates import (
    ContentKNNGenerator,
    GenrePopularityGenerator,
    PopularityGenerator,
)
from spotify_recsys.candidates.base import top_k_indices


def test_top_k_indices():
    scores = np.array([0.5, -np.inf, 0.9, 0.5, 0.1])
    assert top_k_indices(scores, 3).tolist() == [2, 0, 3]
    assert top_k_indices(scores, 10).tolist() == [2, 0, 3, 4]  # -inf is never returned
    assert top_k_indices(np.full(3, -np.inf), 2).size == 0


def test_popularity_orders_and_respects_exclusion(catalog):
    exclude = np.zeros(len(catalog), dtype=bool)
    most_popular = int(np.argmax(catalog.popularity))
    exclude[most_popular] = True

    candidates = PopularityGenerator().fit(catalog).generate(np.array([0]), 10, exclude)
    popularity = [catalog.popularity[c.idx] for c in candidates]
    assert popularity == sorted(popularity, reverse=True)
    assert most_popular not in {c.idx for c in candidates}
    assert [c.rank for c in candidates] == list(range(10))


def test_genre_popularity_stays_in_seed_genres(catalog):
    seeds = seed_indices(catalog, "techno")
    candidates = (
        GenrePopularityGenerator().fit(catalog).generate(seeds, 1000, catalog.exclusion_mask(seeds))
    )
    assert candidates
    assert all("techno" in catalog.tracks["genres"][c.idx] for c in candidates)


@pytest.mark.parametrize("metric", ["cosine", "euclidean"])
def test_content_knn_retrieves_same_genre(catalog, metric):
    seeds = seed_indices(catalog, "jazz")
    generator = ContentKNNGenerator(metric=metric).fit(catalog)
    candidates = generator.generate(seeds, 10, catalog.exclusion_mask(seeds))
    assert len(candidates) == 10
    assert all("jazz" in catalog.tracks["genres"][c.idx] for c in candidates)


def test_content_knn_rejects_unknown_metric():
    with pytest.raises(ValueError, match="metric"):
        ContentKNNGenerator(metric="manhattan")
