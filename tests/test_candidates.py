import numpy as np
import pytest
from conftest import seed_indices

from spotify_recsys.candidates import (
    ContentKNNGenerator,
    GenreContentGenerator,
    GenrePopularityGenerator,
    PopularityGenerator,
)
from spotify_recsys.candidates.base import top_k_indices
from spotify_recsys.catalog import Catalog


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


def test_content_generators_reject_bad_options():
    with pytest.raises(ValueError, match="metric"):
        ContentKNNGenerator(metric="manhattan")
    with pytest.raises(ValueError, match="Euclidean"):
        ContentKNNGenerator(metric="cosine", aggregate="kde")
    with pytest.raises(ValueError, match="aggregate"):
        GenreContentGenerator(aggregate="max")


def two_style_catalog(catalog: Catalog) -> tuple[Catalog, np.ndarray, int, int]:
    """Seeds in two clusters (x = +5 and x = -5), a candidate next to one cluster, and one at
    the midpoint. Every other track is far away."""
    features = np.zeros((len(catalog), 2), dtype=np.float32)
    features[:, 1] = 50.0
    features[:6, 1] = 0.0
    features[:3, 0], features[3:6, 0] = 5.0, -5.0
    near, middle = 6, 7
    features[near], features[middle] = [4.5, 0.0], [0.0, 0.0]
    return Catalog(catalog.tracks, features), np.arange(6), near, middle


@pytest.mark.parametrize("generator", [ContentKNNGenerator, GenreContentGenerator])
def test_kde_keeps_both_styles_where_the_centroid_does_not(catalog, generator):
    toy, seeds, near, middle = two_style_catalog(catalog)
    extra = (
        {"popularity_weight": 0.0, "genre_weight": 0.0}
        if generator is GenreContentGenerator
        else {}
    )
    # The seeds' centroid sits at the midpoint, so centroid scoring prefers the midpoint track.
    centroid = generator(aggregate="centroid", **extra).fit(toy).score_all(seeds)
    assert centroid[middle] > centroid[near]
    # A narrow kernel density over the seeds prefers the track next to actual seeds.
    kde = generator(aggregate="kde", bandwidth=0.2, **extra).fit(toy).score_all(seeds)
    assert kde[near] > kde[middle]


def test_genre_content_scores_only_seed_genres_and_ranks_by_sound(catalog):
    seeds = seed_indices(catalog, "rock")
    features = catalog.features.copy()
    far = catalog.to_indices(["rock-30"])[0]
    features[far] += 10.0  # a rock track that sounds like nothing in the playlist
    toy = Catalog(catalog.tracks, features)
    scores = GenreContentGenerator(popularity_weight=0.0).fit(toy).score_all(seeds)

    in_rock = catalog.tracks["genres"].map(lambda g: "rock" in g).to_numpy()
    assert np.isfinite(scores[in_rock]).all()
    assert np.isneginf(scores[~in_rock]).all()
    assert scores[far] == scores[in_rock].min()


def test_genre_content_popularity_weight_pulls_in_popular_tracks(catalog):
    seeds = seed_indices(catalog, "techno")
    exclude = catalog.exclusion_mask(seeds)

    def mean_popularity(weight: float) -> float:
        generator = GenreContentGenerator(popularity_weight=weight).fit(catalog)
        return np.mean([catalog.popularity[c.idx] for c in generator.generate(seeds, 10, exclude)])

    assert mean_popularity(5.0) > mean_popularity(0.0)
