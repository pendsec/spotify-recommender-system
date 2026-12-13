import pytest

from spotify_recsys.candidates import GenreContentGenerator, SameArtistGenerator
from spotify_recsys.evaluation.candidates import UNION, evaluate_candidates
from spotify_recsys.evaluation.playlists import PlaylistSampler

NS = [5, 10, 40]


@pytest.fixture
def report(catalog, playlist_config):
    playlists = PlaylistSampler(catalog, playlist_config).sample(20, "val")
    generators = [
        ("genre_content", GenreContentGenerator().fit(catalog)),
        ("same_artist", SameArtistGenerator().fit(catalog)),
    ]
    return evaluate_candidates(generators, catalog, playlists, NS, "val")


def test_candidate_report(report):
    summary = report.summary()
    assert list(summary.index) == ["genre_content", "same_artist", UNION]
    for label in summary.index:
        recalls = [summary.loc[label, f"recall@{n}"] for n in NS]
        assert recalls == sorted(recalls)  # a bigger budget never loses recall
        assert 0.0 <= recalls[-1] <= 1.0
    for n in NS:
        assert summary.loc[UNION, f"recall@{n}"] >= summary[f"recall@{n}"].drop(UNION).max()
    assert (summary[f"adds@{NS[-1]}"].drop(UNION) >= 0).all()
    assert (report.per_playlist["genre_content:size@5"] <= 5).all()
    assert "| union |" in report.table()


def test_candidate_labels_must_be_unique(catalog, playlist_config):
    playlists = PlaylistSampler(catalog, playlist_config).sample(2, "val")
    generator = GenreContentGenerator().fit(catalog)
    with pytest.raises(ValueError, match="unique"):
        evaluate_candidates([("a", generator), ("a", generator)], catalog, playlists, NS, "val")
