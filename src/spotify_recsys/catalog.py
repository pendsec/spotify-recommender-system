"""In-memory track catalog shared by candidate generators, rankers, and evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from spotify_recsys.config import FeatureConfig
from spotify_recsys.features import FeatureEncoder


class Catalog:
    """Tracks plus derived arrays, addressed by integer row index.

    Components use integer indices internally. `track_id` strings appear only at the API
    boundary (`to_indices` / `track_ids`).

    `features` is the engineered space that models use. `reference_features` is a fixed space
    (z-scored audio columns) for metrics such as list diversity, so they stay comparable across
    feature-engineering variants. It defaults to `features`.
    """

    def __init__(
        self,
        tracks: pd.DataFrame,
        features: np.ndarray,
        reference_features: np.ndarray | None = None,
        encoder: FeatureEncoder | None = None,
    ):
        if len(tracks) != len(features):
            raise ValueError("tracks and features must have the same length")
        self.tracks = tracks.reset_index(drop=True)
        self.features = features
        self.reference_features = features if reference_features is None else reference_features
        self.encoder = encoder
        self.track_ids: np.ndarray = self.tracks["track_id"].to_numpy()
        self._id_index = pd.Index(self.track_ids)
        if not self._id_index.is_unique:
            raise ValueError("track_id must be unique; run preprocessing first")
        self.song_codes: np.ndarray = pd.factorize(self.tracks["song_key"])[0]
        self.popularity: np.ndarray = self.tracks["popularity"].to_numpy(dtype=np.float64)
        self.genre_names, self.genre_matrix = _membership_matrix(self.tracks["genres"])

    @classmethod
    def from_tracks(
        cls,
        tracks: pd.DataFrame,
        features: FeatureConfig | Sequence[str],
        groups: Sequence[np.ndarray] | None = None,
    ) -> Catalog:
        """Encode features. `features` is a FeatureConfig or, for plain z-scoring, column names.

        `groups` (row positions of training playlists) are needed by learned projections.
        """
        if not isinstance(features, FeatureConfig):
            features = FeatureConfig(audio_columns=list(features))
        encoder = FeatureEncoder(features).fit(tracks, groups)
        plain = FeatureEncoder(FeatureConfig(audio_columns=features.audio_columns))
        reference = plain.fit(tracks).transform(tracks)
        return cls(tracks, encoder.transform(tracks), reference, encoder)

    @classmethod
    def load(
        cls,
        path: Path,
        features: FeatureConfig | Sequence[str],
        groups: Sequence[np.ndarray] | None = None,
    ) -> Catalog:
        return cls.from_tracks(pd.read_parquet(path), features, groups)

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

    def genre_affinity(self, seed_idx: np.ndarray) -> np.ndarray:
        """Per track: summed share of seeds in each of its genres (0 = no genre in common)."""
        seed_share = np.asarray(self.genre_matrix[seed_idx].mean(axis=0)).ravel()
        return self.genre_matrix @ seed_share

    @cached_property
    def _artists(self) -> tuple[np.ndarray, sparse.csr_matrix]:
        return _membership_matrix(self.tracks["artist_list"])

    @property
    def artist_names(self) -> np.ndarray:
        return self._artists[0]

    @property
    def artist_matrix(self) -> sparse.csr_matrix:
        """Binary (n_tracks, n_artists) matrix over every credited artist. Built on first use."""
        return self._artists[1]

    def genre_members(self, genre: str) -> np.ndarray:
        csc, col = self._genre_csc, self._genre_col[genre]
        return csc.indices[csc.indptr[col] : csc.indptr[col + 1]]

    @cached_property
    def _genre_csc(self) -> sparse.csc_matrix:
        return self.genre_matrix.tocsc()

    @cached_property
    def _genre_col(self) -> dict[str, int]:
        return {g: i for i, g in enumerate(self.genre_names)}


def _membership_matrix(lists: pd.Series) -> tuple[np.ndarray, sparse.csr_matrix]:
    """Binary (n_tracks, n_labels) matrix from a column of label lists (genres, artists)."""
    exploded = lists.explode()
    codes, names = pd.factorize(exploded, sort=True)
    rows = exploded.index.to_numpy()
    data = np.ones(len(codes), dtype=np.float64)
    matrix = sparse.csr_matrix((data, (rows, codes)), shape=(len(lists), len(names)))
    matrix.data[:] = 1.0  # a label listed twice on one track still counts once
    return np.asarray(names, dtype=object), matrix
