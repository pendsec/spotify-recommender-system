import numpy as np
import pytest
from conftest import seed_indices

from spotify_recsys.candidates import (
    ContentKNNGenerator,
    GenreContentGenerator,
    GenrePopularityGenerator,
    PopularityGenerator,
    SameArtistGenerator,
)
from spotify_recsys.candidates.base import top_k_indices
from spotify_recsys.candidates.content import logsumexp_rows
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


def test_artist_matrix(catalog):
    matrix = catalog.artist_matrix
    assert matrix.shape == (len(catalog), len(catalog.artist_names))
    assert set(np.unique(matrix.data)) == {1.0}
    row = matrix[catalog.to_indices(["jazz-02"])[0]]
    assert sorted(catalog.artist_names[row.indices]) == ["Featured 2", "Jazz Artist 2"]


def test_same_artist_returns_only_shared_artists_most_shared_first(catalog):
    # Seed artists: Jazz Artist 2 (on both seeds), Featured 2, and Featured 1.
    seeds = catalog.to_indices(["jazz-02", "jazz-07"])
    seed_artists = {a for i in seeds for a in catalog.tracks["artist_list"][i]}
    generator = SameArtistGenerator().fit(catalog)
    candidates = generator.generate(seeds, 1000, catalog.exclusion_mask(seeds))
    shared = [len(seed_artists & set(catalog.tracks["artist_list"][c.idx])) for c in candidates]
    assert candidates and min(shared) >= 1
    assert len(candidates) < len(catalog) - len(seeds)  # tracks sharing no artist are excluded
    scores = [c.score for c in candidates]
    assert scores == sorted(scores, reverse=True)
    # Tracks crediting two seed artists (e.g. jazz-17: Jazz Artist 2 and Featured 2) come first.
    assert shared[0] == max(shared) == 2


def test_logsumexp_rows_matches_scipy():
    from scipy.special import logsumexp

    a = np.random.default_rng(0).normal(scale=50.0, size=(200, 17))
    np.testing.assert_allclose(logsumexp_rows(a), logsumexp(a, axis=1), rtol=1e-12)


@pytest.mark.parametrize("aggregate", ["centroid", "kde"])
def test_content_knn_hnsw_matches_exact_on_a_small_catalog(catalog, aggregate):
    seeds = seed_indices(catalog, "jazz")
    exclude = catalog.exclusion_mask(seeds)
    exact = ContentKNNGenerator(aggregate=aggregate).fit(catalog).generate(seeds, 10, exclude)
    approx = ContentKNNGenerator(aggregate=aggregate, index="hnsw").fit(catalog)
    candidates = approx.generate(seeds, 10, exclude)
    # On ~120 tracks the shortlist covers the catalog and HNSW is exact: same tracks, same scores.
    assert [c.idx for c in candidates] == [c.idx for c in exact]
    assert [c.score for c in candidates] == pytest.approx([c.score for c in exact])
    assert not {c.idx for c in candidates} & set(np.flatnonzero(exclude).tolist())


def test_content_knn_hnsw_needs_euclidean():
    with pytest.raises(ValueError, match="Euclidean"):
        ContentKNNGenerator(metric="cosine", index="hnsw")
