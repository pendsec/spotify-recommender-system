import pytest
from conftest import AUDIO

from spotify_recsys.catalog import Catalog
from spotify_recsys.config import PlaylistConfig
from spotify_recsys.evaluation.playlists import PlaylistSampler, load_playlists, save_playlists


def test_sampling_is_deterministic_per_split(catalog, playlist_config):
    sampler = PlaylistSampler(catalog, playlist_config)
    assert sampler.sample(10, "val") == sampler.sample(10, "val")
    assert sampler.sample(10, "val") != sampler.sample(10, "test")


def test_playlist_invariants(catalog, playlist_config):
    playlists = PlaylistSampler(catalog, playlist_config).sample(50, "val")
    assert {p.strategy for p in playlists} == {"single_genre", "multi_genre"}
    for p in playlists:
        seeds, holdout = set(p.seed_ids), set(p.holdout_ids)
        assert seeds and holdout and not seeds & holdout
        size = len(seeds) + len(holdout)
        assert playlist_config.min_size <= size <= playlist_config.max_size
        assert len(p.genres) == (1 if p.strategy == "single_genre" else 2)

        idx = catalog.to_indices([*p.seed_ids, *p.holdout_ids])
        assert len(set(catalog.song_codes[idx])) == size  # no song appears twice
        for i in idx:
            assert set(catalog.tracks["genres"][i]) & set(p.genres)


def test_identical_genres_are_sampled_as_one(tracks, playlist_config):
    # "jazz-alias" labels exactly the jazz tracks, like singer-songwriter and songwriter.
    aliased = tracks.assign(
        genres=tracks["genres"].map(lambda gs: [*gs, "jazz-alias"] if "jazz" in gs else list(gs))
    )
    sampler = PlaylistSampler(Catalog.from_tracks(aliased, AUDIO), playlist_config)
    assert sampler.eligible_genres == ["jazz", "rock", "techno"]


def test_unknown_strategy_rejected(catalog):
    config = PlaylistConfig(min_size=6, max_size=12, strategies={"mood": 1.0})
    with pytest.raises(ValueError, match="Unknown strategies"):
        PlaylistSampler(catalog, config)


def test_save_load_roundtrip(tmp_path, catalog, playlist_config):
    playlists = PlaylistSampler(catalog, playlist_config).sample(5, "val")
    path = tmp_path / "playlists.parquet"
    save_playlists(playlists, path)
    assert load_playlists(path) == playlists
