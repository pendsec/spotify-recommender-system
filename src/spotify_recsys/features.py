"""Feature engineering: turn tracks into the vectors content similarity runs on.

Every step is optional (see `FeatureConfig`) and comes from a finding in
notebooks/01_eda.ipynb:

- `impute_tempo`: 157 tracks have tempo == 0 because no beat was detected (mostly white-noise
  sleep tracks). The 0 means "not measurable", not "slow". After z-scoring it sits 4 standard
  deviations out, so it is replaced with the median tempo of the track's genre.
- `transforms`: speechiness, liveness, and instrumentalness are long-tailed (skew 1.6 to 4.5),
  so a few extreme tracks dominate Euclidean distance. "quantile" maps a column to a standard
  normal by rank; "log" takes log(x + 0.01).
- `flags`: instrumentalness is close to binary (68% of tracks below 0.01, 19% above 0.5), so
  `instrumental` adds the vocal/instrumental split as its own feature.
- `weights` and `projection`: energy, loudness, and acousticness measure one "intensity" axis
  (|rho| 0.54 to 0.75), which plain Euclidean distance counts three times. "whiten" decorrelates
  the features using the catalog covariance. The other projections learn the metric from
  training playlists:
  - "rca" (Relevant Component Analysis, Bar-Hillel et al., 2005) whitens with respect to the
    average within-playlist covariance, so features that stay consistent inside playlists get
    more weight.
  - "kissme" (Köstinger et al., 2012) uses M = inv(S_similar) - inv(S_dissimilar), projected
    onto the PSD cone. Similar pairs come from the same playlist. Dissimilar pairs come from the
    same genre but not the same playlist, which are the hard negatives a genre-constrained
    retriever faces. A feature gets weight only if it is more consistent within playlists than
    within genres. RCA misses this: most features are already consistent within a genre, so
    they look "relevant" without telling a playlist apart from the rest of its genre.
  - "*_diag" learns per-feature weights only.

Standardization and whitening are fit on the whole catalog. That uses no labels and the catalog
is known at serving time, so nothing leaks. The learned projections use only the `fit_split`
playlists (train by default), never the split being evaluated.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer

from spotify_recsys.config import FeatureConfig

LOG_OFFSET = 0.01
FLAGS: dict[str, Callable[[pd.DataFrame], pd.Series]] = {
    "instrumental": lambda t: t["instrumentalness"] > 0.5,
    "no_beat": lambda t: t["tempo"] == 0,
    "major_mode": lambda t: t["mode"] == 1,
    "explicit": lambda t: t["explicit"].astype(bool),
}


class FeatureEncoder:
    """Imputation -> per-column transforms -> flags -> standardize -> weights -> projection."""

    def __init__(self, config: FeatureConfig):
        self.config = config
        self.feature_names = [*config.audio_columns, *config.flags]

    def fit(
        self, tracks: pd.DataFrame, groups: Sequence[np.ndarray] | None = None
    ) -> FeatureEncoder:
        """Fit on the catalog. `groups` (row positions of training playlists) feed rca."""
        if self.config.impute_tempo:
            measured = tracks["tempo"] > 0
            self._tempo_fallback = float(tracks.loc[measured, "tempo"].median())
            self._tempo_by_genre = (
                tracks.loc[measured, "tempo"].groupby(_primary_genre(tracks)[measured]).median()
            )
        self._quantile: dict[str, QuantileTransformer] = {}
        for col, kind in self.config.transforms.items():
            if kind == "quantile":
                qt = QuantileTransformer(
                    n_quantiles=min(1000, len(tracks)), output_distribution="normal", random_state=0
                )
                self._quantile[col] = qt.fit(self._column(tracks, col)[:, None])

        kissme_needed = self.config.projection.startswith("kissme")
        self._genre_groups = _genre_groups(tracks) if kissme_needed else []
        raw = self._raw(tracks)
        self._mean = raw.mean(axis=0)
        std = raw.std(axis=0)
        self._std = np.where(std > 0, std, 1.0)
        self._weights = np.array([self.config.weights.get(n, 1.0) for n in self.feature_names])
        self.projection_ = self._fit_projection(self._standardize(raw), groups)
        return self

    def transform(self, tracks: pd.DataFrame) -> np.ndarray:
        return (self._standardize(self._raw(tracks)) @ self.projection_).astype(np.float32)

    def input_weights(self) -> pd.Series:
        """How strongly each input feature counts in the final space (mean 1).

        Row norms of the full linear map from standardized inputs to outputs. For "none" this
        is just `weights`; for rca it shows what the learned metric emphasizes.
        """
        norms = np.linalg.norm(self._weights[:, None] * self.projection_, axis=1)
        scale = norms.mean() if norms.any() else 1.0
        return pd.Series(norms / scale, index=self.feature_names)

    def _column(self, tracks: pd.DataFrame, col: str) -> np.ndarray:
        """One audio column after imputation, before transforms."""
        x = tracks[col].to_numpy(dtype=np.float64)
        if col == "tempo" and self.config.impute_tempo:
            missing = x == 0
            if missing.any():
                fill = _primary_genre(tracks)[missing].map(self._tempo_by_genre)
                x = x.copy()
                x[missing] = fill.fillna(self._tempo_fallback).to_numpy(dtype=np.float64)
        return x

    def _raw(self, tracks: pd.DataFrame) -> np.ndarray:
        columns = []
        for col in self.config.audio_columns:
            x = self._column(tracks, col)
            kind = self.config.transforms.get(col)
            if kind == "log":
                if (x < 0).any():
                    raise ValueError(f"log transform needs non-negative values in {col!r}")
                x = np.log(x + LOG_OFFSET)
            elif kind == "quantile":
                x = self._quantile[col].transform(x[:, None]).ravel()
            columns.append(x)
        columns += [FLAGS[f](tracks).to_numpy(dtype=np.float64) for f in self.config.flags]
        return np.column_stack(columns)

    def _standardize(self, raw: np.ndarray) -> np.ndarray:
        return (raw - self._mean) / self._std * self._weights

    def _fit_projection(self, z: np.ndarray, groups: Sequence[np.ndarray] | None) -> np.ndarray:
        kind, dim = self.config.projection, z.shape[1]
        if kind == "none":
            return np.eye(dim)
        if kind == "whiten":
            return self._whiten(np.cov(z, rowvar=False), diagonal=False)
        if not groups:
            raise ValueError(
                f"projection {kind!r} learns from playlists: pass the training playlists "
                "as groups (pipeline.load_catalog does this)"
            )
        within_playlist = within_group_covariance(z, groups)
        diagonal = kind.endswith("_diag")
        if kind.startswith("rca"):
            return self._whiten(within_playlist, diagonal)
        within_genre = within_group_covariance(z, self._genre_groups)
        return kissme(self._shrink(within_playlist), self._shrink(within_genre), diagonal)

    def _shrink(self, cov: np.ndarray) -> np.ndarray:
        """Shrink toward a scaled identity so near-constant directions don't blow up."""
        s, dim = self.config.shrinkage, len(cov)
        return (1 - s) * cov + s * (np.trace(cov) / dim) * np.eye(dim)

    def _whiten(self, cov: np.ndarray, diagonal: bool) -> np.ndarray:
        cov = self._shrink(cov)
        return np.diag(1.0 / np.sqrt(np.diag(cov))) if diagonal else inverse_sqrt(cov)


def within_group_covariance(z: np.ndarray, groups: Sequence[np.ndarray]) -> np.ndarray:
    """Average covariance of the rows inside each group, around each group's own mean."""
    total = np.zeros((z.shape[1], z.shape[1]))
    dof = 0
    for group in groups:
        if len(group) < 2:
            continue
        centered = z[group] - z[group].mean(axis=0)
        total += centered.T @ centered
        dof += len(group) - 1
    if dof == 0:
        raise ValueError("need at least one group with two or more tracks")
    return total / dof


def kissme(similar: np.ndarray, dissimilar: np.ndarray, diagonal: bool = False) -> np.ndarray:
    """Projection W with W @ W.T = PSD part of inv(similar) - inv(dissimilar) (KISSME).

    Directions that vary as much between similar pairs as between dissimilar ones get zero
    weight. With `diagonal`, only the per-feature variances are used. If no direction is more
    consistent within groups (e.g. playlists drawn at random from their genres), the projection
    is all zeros: sound carries no signal, and distance-based scores become constant.
    """
    if diagonal:
        weights = 1.0 / np.diag(similar) - 1.0 / np.diag(dissimilar)
        projection = np.diag(np.sqrt(np.clip(weights, 0.0, None)))
    else:
        eigvals, eigvecs = np.linalg.eigh(np.linalg.inv(similar) - np.linalg.inv(dissimilar))
        projection = eigvecs @ np.diag(np.sqrt(np.clip(eigvals, 0.0, None))) @ eigvecs.T
    if not projection.any():
        warnings.warn(
            "kissme: no feature is more consistent within playlists than within genres; "
            "all features get zero weight",
            stacklevel=2,
        )
    return projection


def inverse_sqrt(cov: np.ndarray) -> np.ndarray:
    """Symmetric inverse square root of a positive-definite matrix (ZCA whitening)."""
    eigvals, eigvecs = np.linalg.eigh(cov)
    return eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T


def _genre_groups(tracks: pd.DataFrame) -> list[np.ndarray]:
    """Row positions of each genre's tracks (the negatives for kissme)."""
    if "genres" not in tracks:
        return [np.arange(len(tracks))]
    exploded = tracks["genres"].reset_index(drop=True).explode()  # index = row position
    return [np.asarray(rows) for rows in exploded.groupby(exploded).groups.values()]


def _primary_genre(tracks: pd.DataFrame) -> pd.Series:
    if "genres" not in tracks:
        return pd.Series("", index=tracks.index)
    return tracks["genres"].str[0]
