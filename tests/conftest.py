"""Shared fixtures: a tiny made-up catalog with the same quirks as the real Kaggle file, and
playlists in the format of the Spotify Playlists dataset.

Three genres, each a tight cluster in audio-feature space, so content-based retrieval has a
known right answer. Includes a track listed under two genres, a re-released song under a
second track_id, and a row with missing metadata.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from spotify_recsys.catalog import Catalog
from spotify_recsys.config import PlaylistConfig
from spotify_recsys.data.playlists import (
    COLUMNS,
    CSV_MEMBER,
    EvalPlaylist,
    make_benchmark,
    match_to_catalog,
)
from spotify_recsys.data.preprocess import RAW_COLUMNS, clean_tracks

ROOT = Path(__file__).resolve().parents[1]
AUDIO = [
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
]
GENRES = ["jazz", "rock", "techno"]
TRACKS_PER_GENRE = 40


def make_raw(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for g, genre in enumerate(GENRES):
        center = np.zeros(len(AUDIO))
        center[g] = 3.0
        for i in range(TRACKS_PER_GENRE):
            features = center + rng.normal(0, 0.3, len(AUDIO))
            rows.append(
                {
                    "track_id": f"{genre}-{i:02d}",
                    "artists": f"{genre.title()} Artist {i % 5};Featured {i % 3}",
                    "album_name": f"{genre.title()} Album {i % 4}",
                    "track_name": f"{genre.title()} Song {i}",
                    "popularity": int(rng.integers(0, 90)),
                    "duration_ms": 200_000,
                    "explicit": False,
                    "key": 0,
                    "mode": 1,
                    "time_signature": 4,
                    "track_genre": genre,
                    **dict(zip(AUDIO, features, strict=True)),
                }
            )
    raw = pd.DataFrame(rows)
    second_genre = raw[raw.track_id == "rock-00"].assign(track_genre="jazz", popularity=99)
    rerelease = raw[raw.track_id == "rock-01"].assign(track_id="rock-01-single", album_name="EP")
    missing_name = raw.iloc[[0]].assign(track_id="broken", track_name=None)
    return pd.concat([raw, second_genre, rerelease, missing_name], ignore_index=True)[RAW_COLUMNS]


@pytest.fixture(scope="session")
def raw() -> pd.DataFrame:
    return make_raw()


@pytest.fixture(scope="session")
def tracks(raw: pd.DataFrame) -> pd.DataFrame:
    return clean_tracks(raw)


@pytest.fixture(scope="session")
def catalog(tracks: pd.DataFrame) -> Catalog:
    return Catalog.from_tracks(tracks, AUDIO)


def song(genre: str, i: int) -> tuple[str, str]:
    """(artist, track) as the playlists file names a fixture track: first credited artist only."""
    return f"{genre.title()} Artist {i % 5}", f"{genre.title()} Song {i}"


def playlist_rows(user: str, name: str, songs: list[tuple[str, str]]) -> list[dict[str, str]]:
    return [
        {"user_id": user, "artistname": a, "trackname": t, "playlistname": name} for a, t in songs
    ]


def benchmark_rows(n_users: int) -> pd.DataFrame:
    """One playlist per user: 8 consecutive songs from one genre, or for every fourth user
    3, 3, and 2 from the three genres (a `mixed` playlist).

    Consecutive songs spread over the fixture's artists, so no artist covers half a playlist.
    Start positions differ between users (skipping the special rows 00 and 01), so playlists
    overlap little.
    """
    rows = []
    for u in range(n_users):
        start = 2 + (3 * u) % (TRACKS_PER_GENRE - 10)
        order = [GENRES[(u + g) % 3] for g in range(3)]
        genres = (
            [*[order[0]] * 3, *[order[1]] * 3, *[order[2]] * 2] if u % 4 == 3 else [order[0]] * 8
        )
        songs = [song(g, start + j) for j, g in enumerate(genres)]
        rows += playlist_rows(f"user{u}", f"mix {u}", songs)
    return pd.DataFrame(rows, columns=COLUMNS)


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


@pytest.fixture(scope="session")
def playlists(catalog: Catalog, tracks: pd.DataFrame) -> list[EvalPlaylist]:
    """20 benchmark playlists, all in one split."""
    config = PlaylistConfig(min_size=4, max_size=12, max_tracks=None, splits={"val": 1.0})
    return make_benchmark(match_to_catalog(benchmark_rows(20), tracks), catalog, config)["val"]


def seed_indices(catalog: Catalog, genre: str, n: int = 5) -> np.ndarray:
    """Plain single-genre seeds (skips the special rows 00 and 01)."""
    return catalog.to_indices([f"{genre}-{i:02d}" for i in range(2, 2 + n)])
