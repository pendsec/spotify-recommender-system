"""Shared fixtures: a tiny synthetic catalog with the same quirks as the real Kaggle file.

Three genres, each a tight cluster in audio-feature space, so content-based retrieval has a
known right answer. Includes a track listed under two genres, a re-released song under a
second track_id, and a row with missing metadata.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from spotify_recsys.catalog import Catalog
from spotify_recsys.config import PlaylistConfig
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


@pytest.fixture
def playlist_config() -> PlaylistConfig:
    return PlaylistConfig(seed=7, min_size=6, max_size=12, splits={"val": 30})


def seed_indices(catalog: Catalog, genre: str, n: int = 5) -> np.ndarray:
    """Plain single-genre seeds (skips the special rows 00 and 01)."""
    return catalog.to_indices([f"{genre}-{i:02d}" for i in range(2, 2 + n)])
