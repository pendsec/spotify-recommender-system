import pickle

import numpy as np
import pytest

from spotify_recsys.index import VectorIndex, benchmark_index, neighbor_recall


@pytest.fixture(scope="module")
def vectors():
    return np.random.default_rng(0).normal(size=(2000, 8))


def brute_force(vectors, queries, k):
    d2 = ((queries[:, None, :] - vectors[None, :, :]) ** 2).sum(axis=2)
    return np.argsort(d2, axis=1, kind="stable")[:, :k]


def test_exact_index_matches_brute_force(vectors):
    queries = vectors[:20] + 0.01
    _, ids = VectorIndex("exact").build(vectors).search(queries, 10)
    np.testing.assert_array_equal(ids, brute_force(vectors, queries, 10))


def test_hnsw_finds_nearly_all_true_neighbours(vectors):
    queries = vectors[:100] + 0.05
    exact, _ = VectorIndex("exact").build(vectors).search(queries, 10)
    approx, _ = VectorIndex("hnsw", ef_search=64).build(vectors).search(queries, 10)
    assert neighbor_recall(exact, approx) >= 0.95


@pytest.mark.parametrize("kind", ["exact", "hnsw"])
@pytest.mark.parametrize("brute_force_below", [0, 10_000])  # graph/flat search vs. subset scan
def test_allowed_mask_restricts_results(vectors, kind, brute_force_below):
    index = VectorIndex(kind, brute_force_below=brute_force_below).build(vectors)
    allowed = np.zeros(len(vectors), dtype=bool)
    allowed[::2] = True
    _, ids = index.search(vectors[:5], 10, allowed=allowed)
    assert (ids % 2 == 0).all() and (ids >= 0).all()


@pytest.mark.parametrize("kind", ["exact", "hnsw"])
def test_selective_filter_is_exact_and_pads(vectors, kind):
    index = VectorIndex(kind).build(vectors)
    allowed = np.zeros(len(vectors), dtype=bool)
    allowed[::2] = True
    _, ids = index.search(vectors[:5], 10, allowed=allowed)
    assert (ids % 2 == 0).all()

    only_three = np.zeros(len(vectors), dtype=bool)
    only_three[[3, 30, 300]] = True
    distances, ids = index.search(vectors[:1], 5, allowed=only_three)
    assert sorted(ids[0, :3]) == [3, 30, 300]
    assert (ids[0, 3:] == -1).all() and np.isinf(distances[0, 3:]).all()


def test_index_survives_pickling(vectors):
    index = VectorIndex("hnsw").build(vectors)
    clone = pickle.loads(pickle.dumps(index))
    np.testing.assert_array_equal(clone.search(vectors[:5], 5)[1], index.search(vectors[:5], 5)[1])


def test_index_errors():
    with pytest.raises(ValueError, match="kind"):
        VectorIndex("ivf")
    with pytest.raises(RuntimeError, match="build"):
        VectorIndex("exact").search(np.zeros((1, 3)), 1)


def test_neighbor_recall_counts_ties_as_found():
    inf = np.inf
    exact = np.array([[1.0, 2.0, 3.0], [1.0, 2.0, inf]])  # second query: only 2 neighbours exist
    # Query 1: a different track at the k-th distance (a tie) counts, one too far does not.
    approx = np.array([[1.0, 3.0, 3.5], [1.0, 2.5, inf]])
    assert neighbor_recall(exact, approx) == pytest.approx(3 / 5)


def test_benchmark_index(vectors):
    table = benchmark_index(vectors, vectors[:20] + 0.05, ks=(5,), ef_searches=(16, 64))
    assert list(table.index) == ["exact", "hnsw ef_search=16", "hnsw ef_search=64"]
    assert table.loc["exact", "recall@5"] == 1.0
    assert {"p95 ms @5", "build s", "size MB"} <= set(table.columns)
