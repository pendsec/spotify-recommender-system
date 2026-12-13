import pandas as pd
import pytest
from conftest import AUDIO

from spotify_recsys.catalog import Catalog
from spotify_recsys.data.preprocess import clean_tracks, load_raw, run_preprocess


def test_one_row_per_track(raw, tracks):
    assert tracks["track_id"].is_unique
    assert "broken" not in set(tracks["track_id"])
    assert len(tracks) == raw["track_id"].nunique() - 1


def test_multi_genre_rows_collapse(tracks):
    row = tracks.set_index("track_id").loc["rock-00"]
    assert list(row["genres"]) == ["jazz", "rock"]
    assert row["popularity"] == 99  # max across the duplicate rows


def test_rereleases_share_song_key(tracks):
    keys = tracks.set_index("track_id")["song_key"]
    assert keys["rock-01"] == keys["rock-01-single"]
    assert keys["rock-01"] != keys["rock-02"]


@pytest.mark.parametrize(
    "suffix", ["Remastered 2011", "2011 Remaster", "Remastered", "Radio Edit", "Single Version"]
)
def test_reissue_suffixes_share_song_key_but_other_versions_do_not(raw, suffix):
    original = raw[raw["track_id"] == "rock-03"]
    extra = pd.concat(
        [
            original.assign(track_id="reissue", track_name=f"Rock Song 3 - {suffix}"),
            original.assign(track_id="remix", track_name="Rock Song 3 - Club Remix"),
            original.assign(track_id="live", track_name="Rock Song 3 - Live"),
        ]
    )
    keys = clean_tracks(pd.concat([raw, extra])).set_index("track_id")["song_key"]
    assert keys["reissue"] == keys["rock-03"]
    assert keys["remix"] != keys["rock-03"]
    assert keys["live"] != keys["rock-03"]


def test_artists_split(tracks):
    row = tracks.set_index("track_id").loc["jazz-02"]
    assert list(row["artist_list"]) == ["Jazz Artist 2", "Featured 2"]


def test_load_raw_validates_columns(tmp_path, raw):
    path = tmp_path / "bad.csv"
    raw.drop(columns="tempo").to_csv(path, index=False)
    with pytest.raises(ValueError, match="tempo"):
        load_raw(path)


def test_run_preprocess_roundtrip(tmp_path, raw, tracks):
    raw_path, out_path = tmp_path / "raw.csv", tmp_path / "processed" / "tracks.parquet"
    raw.to_csv(raw_path, index=False)
    stats = run_preprocess(raw_path, out_path)
    assert stats["tracks"] == len(tracks)
    assert stats["unique_songs"] == len(tracks) - 1
    assert stats["multi_genre_tracks"] == 1
    # List columns must survive the parquet round trip for the catalog to load.
    catalog = Catalog.from_tracks(pd.read_parquet(out_path), AUDIO)
    assert set(catalog.genre_names) == {"jazz", "rock", "techno"}
