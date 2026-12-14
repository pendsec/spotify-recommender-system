import zipfile
from pathlib import Path

import pandas as pd
import pytest

from spotify_recsys.config import RealPlaylistConfig
from spotify_recsys.data.real_playlists import (
    COLUMNS,
    CSV_MEMBER,
    make_benchmark,
    match_to_catalog,
    playlist_table,
    read_playlist_rows,
    user_splits,
)

CONFIG = RealPlaylistConfig(
    min_size=4, max_size=8, max_tracks=10, splits={"train": 0.5, "val": 0.5}
)


def song(genre: str, i: int) -> tuple[str, str]:
    """(artist, track) as the source file names a fixture track: first credited artist only."""
    return f"{genre.title()} Artist {i % 5}", f"{genre.title()} Song {i}"


def playlist_rows(user: str, name: str, songs: list[tuple[str, str]]) -> list[dict[str, str]]:
    return [
        {"user_id": user, "artistname": a, "trackname": t, "playlistname": name} for a, t in songs
    ]


def fake_rows() -> pd.DataFrame:
    jazz = [song("jazz", i) for i in range(2, 8)]
    rows = [
        *playlist_rows("u1", "late night", jazz),
        *playlist_rows("u1", "Starred", jazz),  # auto-generated
        *playlist_rows("u2", "Jazz Artist 2 – Jazz Album", jazz),  # album copy
        *playlist_rows("u2", "short", jazz[:3]),  # too few songs
        *playlist_rows("u3", "everything", [song("rock", i) for i in range(2, 12)]),  # too many
        *playlist_rows("u4", "copied", jazz),  # duplicate of u1/late night
        *playlist_rows("u8", "edited copy", jazz[:5]),  # near-copy: Jaccard 5/6 with late night
        # too many tracks in all, though only 5 are in the catalog
        *playlist_rows("u5", "library", [*jazz[:5], *[("Nobody", f"Track {i}") for i in range(6)]]),
        *playlist_rows(
            "u6",
            "mixed bag",
            [
                ("JAZZ  artist 3", "jazz song 8 - Remastered 2011"),  # case, spaces, re-issue
                song("jazz", 4),
                song("rock", 3),
                song("rock", 1),  # two releases: rock-01 and rock-01-single
                song("techno", 5),
                ("Unknown", "Not In The Catalog"),
                song("rock", 3),  # listed twice
            ],
        ),
    ]
    return pd.DataFrame(rows, columns=COLUMNS)


@pytest.fixture
def playlist_tracks(tracks):
    return match_to_catalog(fake_rows(), tracks)


def test_matching(playlist_tracks):
    mixed = playlist_tracks[playlist_tracks["playlist_id"] == "u6/mixed bag"]
    # Normalized names match, the unknown song doesn't, and a repeated song counts once.
    # The more popular release stands in for a song (here a tie, broken by track_id).
    assert mixed["track_id"].tolist() == ["jazz-08", "jazz-04", "rock-03", "rock-01", "techno-05"]
    # n_tracks counts every distinct track in the source playlist, matched or not.
    assert mixed["n_tracks"].unique().tolist() == [6]


def test_playlist_table_records_why_playlists_are_left_out(playlist_tracks):
    table = playlist_table(playlist_tracks, CONFIG)
    assert table["excluded"].to_dict() == {
        "u1/Starred": "auto-generated",
        "u1/late night": "",
        "u2/Jazz Artist 2 – Jazz Album": "album copy",
        "u2/short": "too few songs",
        "u3/everything": "too many songs",
        "u4/copied": "duplicate",
        "u5/library": "too many tracks",
        "u6/mixed bag": "",
        "u8/edited copy": "duplicate",
    }
    # Every playlist of a user is in the user's split.
    assert (table.groupby("user_id")["split"].nunique() == 1).all()


def test_make_benchmark(catalog, playlist_tracks):
    splits = make_benchmark(playlist_tracks, catalog, CONFIG)
    assert splits == make_benchmark(playlist_tracks, catalog, CONFIG)  # deterministic
    playlists = {p.playlist_id: p for ps in splits.values() for p in ps}
    assert set(playlists) == {"u1/late night", "u6/mixed bag"}

    late_night, mixed = playlists["u1/late night"], playlists["u6/mixed bag"]
    for p in (late_night, mixed):
        seeds, holdout = set(p.seed_ids), set(p.holdout_ids)
        assert abs(len(seeds) - len(holdout)) <= 1 and not seeds & holdout
    assert set(late_night.seed_ids) | set(late_night.holdout_ids) == {
        f"jazz-{i:02d}" for i in range(2, 8)
    }
    assert (late_night.strategy, late_night.genres[0]) == ("one_genre", "jazz")
    assert mixed.strategy == "mixed"  # no artist or genre covers half the songs


def test_one_artist_segment(catalog, tracks):
    songs = [song("jazz", i) for i in (2, 7, 12, 17)]  # all by Jazz Artist 2
    rows = pd.DataFrame(playlist_rows("u1", "jazz artist 2", songs), columns=COLUMNS)
    splits = make_benchmark(match_to_catalog(rows, tracks), catalog, CONFIG)
    assert [p.strategy for ps in splits.values() for p in ps] == ["one_artist"]


def test_user_splits_are_stable_and_follow_the_shares():
    users = pd.Series([f"user{i}" for i in range(4000)])
    config = RealPlaylistConfig(splits={"train": 0.7, "val": 0.15, "test": 0.15})
    split = user_splits(users, config)
    shares = split.value_counts(normalize=True)
    for name, share in config.splits.items():
        assert shares[name] == pytest.approx(share, abs=0.03)
    # A user's split doesn't depend on which other users are present.
    assert user_splits(users[:100], config).tolist() == split[:100].tolist()
    other_seed = user_splits(users, config.model_copy(update={"seed": 1}))
    assert (other_seed != split).any()


def test_split_shares_must_sum_to_one():
    with pytest.raises(ValueError, match="sum to 1"):
        RealPlaylistConfig(splits={"train": 0.7, "val": 0.2})


def write_zip(path: Path, rows: pd.DataFrame, extra_lines: tuple[str, ...] = ()) -> Path:
    """The source file's format: every field quoted, a space after each comma in the header."""
    lines = ['"user_id", "artistname", "trackname", "playlistname"']
    for r in rows.itertuples(index=False):
        lines.append(",".join(f'"{v}"' for v in r))
    lines += extra_lines
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(CSV_MEMBER, "\n".join(lines) + "\n")
        archive.writestr("README.txt", "readme")
    return path


def test_read_playlist_rows(tmp_path):
    rows = fake_rows()
    extra = (
        '"u7","AC/DC","Back In Black","\\m/"',  # backslash escape
        # Unescaped quotes, then a comma: one field too many, so the line is skipped
        '"u7","Glenn Gould",""Kyllikki" - Pieces for Piano, Op. 41","Piano"',
        '"u7","","No Artist","Piano"',  # missing artist: dropped
    )
    read = read_playlist_rows(write_zip(tmp_path / "playlists.zip", rows, extra))
    assert read.columns.tolist() == COLUMNS
    assert len(read) == len(rows) + 1
    assert read.iloc[-1].tolist() == ["u7", "AC/DC", "Back In Black", "m/"]
