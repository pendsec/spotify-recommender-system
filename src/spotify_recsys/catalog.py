"""In-memory track catalog shared by candidate generators, rankers, and evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from spotify_recsys.features import AudioFeatureEncoder


class Catalog:
    """Tracks plus derived arrays, addressed by integer row index.

    Components use integer indices internally. `track_id` strings appear only at the API
    boundary (`to_indices` / `track_ids`).
    """

    def __init__(self, tracks: pd.DataFrame, features: np.ndarray):
        if len(tracks) != len(features):
            raise ValueError("tracks and features must have the same length")
        self.tracks = tracks.reset_index(drop=True)
        self.features = features
        self.track_ids: np.ndarray = self.tracks["track_id"].to_numpy()
        self._id_index = pd.Index(self.track_ids)
        if not self._id_index.is_unique:
            raise ValueError("track_id must be unique; run preprocessing first")
        self.song_codes: np.ndarray = pd.factorize(self.tracks["song_key"])[0]
        self.popularity: np.ndarray = self.tracks["popularity"].to_numpy(dtype=np.float64)
        self.genre_names, self.genre_matrix = _genre_matrix(self.tracks["genres"])

    @classmethod
    def from_tracks(cls, tracks: pd.DataFrame, feature_columns: Sequence[str]) -> Catalog:
        encoder = AudioFeatureEncoder(feature_columns).fit(tracks)
        return cls(tracks, encoder.transform(tracks))

    @classmethod
    def load(cls, path: Path, feature_columns: Sequence[str]) -> Catalog:
        return cls.from_tracks(pd.read_parquet(path), feature_columns)

    def __len__(self) -> int:
        return len(self.tracks)

    def to_indices(self, track_ids: Sequence[str]) -> np.ndarray:
        track_ids = list(track_ids)
        idx = self._id_index.get_indexer(track_ids)
        if (idx < 0).any():
            unknown = [t for t, i in zip(track_ids, idx, strict=True) if i < 0]
            raise KeyError(f"Unknown track_id(s): {unknown[:5]}")
        return idx

    def exclusion_mask(self, seed_idx: np.ndarray) -> np.ndarray:
        """True for tracks that must not be recommended: the seeds and re-releases of them."""
        return np.isin(self.song_codes, self.song_codes[seed_idx])

    def genre_members(self, genre: str) -> np.ndarray:
        csc, col = self._genre_csc, self._genre_col[genre]
        return csc.indices[csc.indptr[col] : csc.indptr[col + 1]]

    @cached_property
    def _genre_csc(self) -> sparse.csc_matrix:
        return self.genre_matrix.tocsc()

    @cached_property
    def _genre_col(self) -> dict[str, int]:
        return {g: i for i, g in enumerate(self.genre_names)}


def _genre_matrix(genres: pd.Series) -> tuple[np.ndarray, sparse.csr_matrix]:
    """Binary (n_tracks, n_genres) membership matrix from a column of genre lists."""
    exploded = genres.explode()
    codes, names = pd.factorize(exploded, sort=True)
    rows = exploded.index.to_numpy()
    data = np.ones(len(codes), dtype=np.float64)
    matrix = sparse.csr_matrix((data, (rows, codes)), shape=(len(genres), len(names)))
    return np.asarray(names, dtype=object), matrix
