import numpy as np
import pandas as pd
import pytest
from conftest import AUDIO

from spotify_recsys.catalog import Catalog
from spotify_recsys.config import FeatureConfig
from spotify_recsys.features import FeatureEncoder, kissme, within_group_covariance


def config(**kwargs) -> FeatureConfig:
    return FeatureConfig(audio_columns=AUDIO, **kwargs)


@pytest.fixture
def skewed(tracks: pd.DataFrame) -> pd.DataFrame:
    """The made-up tracks with real-data quirks: long tails and a tempo-0 track."""
    rng = np.random.default_rng(1)
    out = tracks.copy()
    out["speechiness"] = rng.exponential(0.05, len(out)) ** 2
    out["instrumentalness"] = np.where(rng.random(len(out)) < 0.7, 0.0, 0.9)
    out.loc[out["track_id"] == "jazz-05", "tempo"] = 0.0
    return out


def test_default_is_plain_zscore(tracks):
    x = FeatureEncoder(config()).fit(tracks).transform(tracks)
    assert x.shape == (len(tracks), len(AUDIO))
    np.testing.assert_allclose(x.mean(axis=0), 0, atol=1e-5)
    np.testing.assert_allclose(x.std(axis=0), 1, atol=1e-4)


def test_impute_tempo_uses_genre_median_and_flag_keeps_the_signal(skewed):
    encoder = FeatureEncoder(config(impute_tempo=True, flags=["no_beat"])).fit(skewed)
    raw = encoder._raw(skewed)
    row = skewed.index[skewed["track_id"] == "jazz-05"][0]
    jazz = skewed["genres"].str[0].eq("jazz") & skewed["tempo"].gt(0)
    assert raw[row, AUDIO.index("tempo")] == pytest.approx(skewed.loc[jazz, "tempo"].median())
    assert raw[:, -1].sum() == 1 and raw[row, -1] == 1


def test_quantile_transform_removes_the_tail(skewed):
    encoder = FeatureEncoder(config(transforms={"speechiness": "quantile"})).fit(skewed)
    col = encoder.transform(skewed)[:, AUDIO.index("speechiness")]
    assert abs(pd.Series(col).skew()) < 0.5 < skewed["speechiness"].skew()
    order = np.argsort(skewed["speechiness"].to_numpy(), kind="stable")
    assert np.all(np.diff(col[order]) >= -1e-6)  # ranks are preserved


def test_log_transform_rejects_negative_values(skewed):
    with pytest.raises(ValueError, match="non-negative"):
        FeatureEncoder(config(transforms={"loudness": "log"})).fit(skewed.assign(loudness=-5.0))


def test_flags_and_weights(skewed):
    encoder = FeatureEncoder(config(flags=["instrumental"], weights={"instrumental": 2.0}))
    x = encoder.fit(skewed).transform(skewed)
    assert encoder.feature_names[-1] == "instrumental"
    assert x[:, -1].std() == pytest.approx(2.0, rel=1e-4)
    assert encoder.input_weights()["instrumental"] > encoder.input_weights()["energy"]


def test_whiten_decorrelates(tracks):
    x = FeatureEncoder(config(projection="whiten", shrinkage=0.0)).fit(tracks).transform(tracks)
    np.testing.assert_allclose(np.cov(x, rowvar=False), np.eye(len(AUDIO)), atol=1e-3)


def test_rca_whitens_within_playlists(tracks):
    rng = np.random.default_rng(0)
    groups = [rng.choice(len(tracks), 10, replace=False) for _ in range(50)]
    encoder = FeatureEncoder(config(projection="rca", shrinkage=0.0)).fit(tracks, groups)
    x = encoder.transform(tracks).astype(np.float64)
    np.testing.assert_allclose(within_group_covariance(x, groups), np.eye(len(AUDIO)), atol=1e-3)


def test_rca_upweights_features_that_are_consistent_within_playlists(tracks):
    # Playlists drawn from single genres: each genre is a cluster on its own feature axis, so
    # those three features vary far less within playlists than overall.
    genre_of = tracks["genres"].str[0].to_numpy()
    groups = [np.flatnonzero(genre_of == g)[:20] for g in ("jazz", "rock", "techno")]
    weights = FeatureEncoder(config(projection="rca_diag")).fit(tracks, groups).input_weights()
    assert weights[AUDIO[:3]].min() > weights[AUDIO[3:]].max()


def test_kissme_ignores_features_that_only_separate_genres(tracks):
    # Playlists of tracks with similar valence inside one genre. The genre axes barely vary
    # inside any playlist, so RCA weights them most. KISSME sees that they vary just as little
    # inside the whole genre, so it puts the weight on valence, which tells playlists apart.
    genre_of = tracks["genres"].str[0].to_numpy()
    valence = tracks["valence"].to_numpy()
    groups = []
    for genre in ("jazz", "rock", "techno"):
        members = np.flatnonzero(genre_of == genre)
        groups += np.array_split(members[np.argsort(valence[members])], 4)
    rca = FeatureEncoder(config(projection="rca_diag")).fit(tracks, groups).input_weights()
    kissme = FeatureEncoder(config(projection="kissme_diag")).fit(tracks, groups).input_weights()
    assert rca.idxmax() in AUDIO[:3]
    assert kissme.idxmax() == "valence"
    # With 10-track playlists, sampling noise leaves the genre axes some weight; the real train
    # split (thousands of playlists) estimates the variances far more tightly.
    assert kissme["valence"] > 1.5 * kissme[AUDIO[:3]].max()

    full = FeatureEncoder(config(projection="kissme")).fit(tracks, groups).input_weights()
    assert full.idxmax() == "valence"


@pytest.mark.parametrize("diagonal", [True, False])
def test_kissme_with_nothing_to_learn_gives_zero_weights(diagonal):
    # Within-group pairs vary more than across-group pairs: no direction is informative.
    with pytest.warns(UserWarning, match="zero weight"):
        projection = kissme(2.0 * np.eye(3), np.eye(3), diagonal=diagonal)
    np.testing.assert_allclose(projection, 0.0)


def test_learned_projection_needs_playlists(tracks):
    with pytest.raises(ValueError, match="learns from playlists"):
        FeatureEncoder(config(projection="rca")).fit(tracks)


def test_config_validation():
    with pytest.raises(ValueError, match="unknown features"):
        config(transforms={"nope": "log"})
    with pytest.raises(ValueError, match="unknown features"):
        config(weights={"instrumental": 2.0})  # a flag that isn't enabled
    with pytest.raises(ValueError, match="impute_tempo"):
        FeatureConfig(audio_columns=["energy"], impute_tempo=True)


def test_catalog_keeps_a_fixed_reference_space(tracks):
    plain = Catalog.from_tracks(tracks, AUDIO)
    engineered = Catalog.from_tracks(tracks, config(projection="whiten", flags=["major_mode"]))
    assert engineered.features.shape[1] == len(AUDIO) + 1
    np.testing.assert_allclose(engineered.reference_features, plain.features)
