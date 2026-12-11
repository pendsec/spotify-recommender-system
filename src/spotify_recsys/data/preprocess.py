"""Clean the raw Kaggle CSV into one row per track.

Quirks of the raw file that this handles:
- It has one row per (track, genre): the same `track_id` repeats under several `track_genre`
  labels. We collapse to one row per track with a `genres` list. Audio features are identical
  across the repeats; popularity occasionally differs (snapshot timing), so we keep the max.
- The same recording often exists under several `track_id`s (single vs. album vs. compilation
  release). `song_key` groups those so a recommender never returns a re-release of a seed.
- A few rows are missing the track/artist/album name and are dropped.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

RAW_COLUMNS = [
    "track_id",
    "artists",
    "album_name",
    "track_name",
    "popularity",
    "duration_ms",
    "explicit",
    "danceability",
    "energy",
    "key",
    "loudness",
    "mode",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "time_signature",
    "track_genre",
]


def load_raw(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = sorted(set(RAW_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f"{path} is missing expected columns: {missing}")
    return df[RAW_COLUMNS]


def clean_tracks(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.dropna(subset=["track_id", "track_name", "artists", "album_name"])

    by_track = df.groupby("track_id", sort=False)
    tracks = df.drop_duplicates("track_id").drop(columns="track_genre").set_index("track_id")
    tracks["genres"] = by_track["track_genre"].agg(lambda s: sorted(set(s)))
    tracks["popularity"] = by_track["popularity"].max()
    tracks = tracks.reset_index()

    tracks["artist_list"] = tracks["artists"].str.split(";").map(lambda xs: [a.strip() for a in xs])
    tracks["song_key"] = _normalize(tracks["track_name"]) + " - " + _normalize(tracks["artists"])
    return tracks


def _normalize(s: pd.Series) -> pd.Series:
    return s.str.lower().str.split().str.join(" ")


def run_preprocess(raw_path: Path, out_path: Path) -> dict[str, int]:
    raw = load_raw(raw_path)
    tracks = clean_tracks(raw)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tracks.to_parquet(out_path, index=False)
    return {
        "raw_rows": len(raw),
        "tracks": len(tracks),
        "unique_songs": tracks["song_key"].nunique(),
        "multi_genre_tracks": int((tracks["genres"].map(len) > 1).sum()),
        "genres": raw["track_genre"].nunique(),
        # tempo == 0 marks failed audio analysis (silence, noise, spoken word): an EDA follow-up.
        "zero_tempo_tracks": int((tracks["tempo"] == 0).sum()),
    }
