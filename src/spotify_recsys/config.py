"""Typed, validated project configuration loaded from YAML (see configs/default.yaml).

Relative paths are resolved against the current working directory, so run the CLI from the
repo root.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator

Benchmark = Literal["synthetic", "real"]


class DataConfig(BaseModel):
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    raw_filename: str = "dataset.csv"
    playlists_filename: str = "spotify_playlists.zip"
    # The playlists that learned features are fit on and pipelines are evaluated against:
    # sampled from the catalog (synthetic) or real user playlists matched to it (real).
    benchmark: Benchmark = "synthetic"

    @property
    def raw_path(self) -> Path:
        return self.raw_dir / self.raw_filename

    @property
    def raw_playlists_path(self) -> Path:
        return self.raw_dir / self.playlists_filename

    @property
    def tracks_path(self) -> Path:
        return self.processed_dir / "tracks.parquet"

    @property
    def playlist_tracks_path(self) -> Path:
        """Every real playlist's catalog songs, before the benchmark's filters."""
        return self.processed_dir / "real_playlist_tracks.parquet"

    def playlists_path(self, split: str) -> Path:
        prefix = "playlists" if self.benchmark == "synthetic" else "real_playlists"
        return self.processed_dir / f"{prefix}_{split}.parquet"

    @property
    def make_playlists_hint(self) -> str:
        """The command that creates this benchmark's playlist files."""
        steps = "recsys download-playlists, then " if self.benchmark == "real" else ""
        return f"run `{steps}recsys make-playlists --benchmark {self.benchmark}`"


Transform = Literal["log", "quantile"]
Flag = Literal["instrumental", "no_beat", "major_mode", "explicit"]
Projection = Literal["none", "whiten", "rca", "rca_diag", "kissme", "kissme_diag"]
LEARNED_PROJECTIONS = ("rca", "rca_diag", "kissme", "kissme_diag")


class FeatureConfig(BaseModel):
    """How tracks become feature vectors for content similarity (see features.py).

    The defaults reproduce v0: z-scored `audio_columns` and nothing else.
    """

    audio_columns: list[str] = Field(min_length=1)
    # Replace tempo == 0 (no beat detected) with the median tempo of the track's genre.
    impute_tempo: bool = False
    # Per-column transforms applied before standardization, for long-tailed features.
    transforms: dict[str, Transform] = Field(default_factory=dict)
    # Binary features appended after the audio columns.
    flags: list[Flag] = Field(default_factory=list)
    # Per-feature multipliers after standardization (audio columns or flags; default 1).
    weights: dict[str, float] = Field(default_factory=dict)
    # Linear map applied last. whiten: decorrelate using the catalog covariance. rca and kissme
    # learn a metric from the playlists in `fit_split`; *_diag learns per-feature weights only.
    projection: Projection = "none"
    shrinkage: float = Field(default=0.1, ge=0, le=1)
    fit_split: str = "train"

    @property
    def learned(self) -> bool:
        return self.projection in LEARNED_PROJECTIONS

    @model_validator(mode="after")
    def _check(self) -> FeatureConfig:
        unknown = set(self.transforms) - set(self.audio_columns)
        unknown |= set(self.weights) - set(self.audio_columns) - set(self.flags)
        if unknown:
            raise ValueError(f"transforms/weights name unknown features: {sorted(unknown)}")
        if self.impute_tempo and "tempo" not in self.audio_columns:
            raise ValueError("impute_tempo needs 'tempo' in audio_columns")
        return self


class PlaylistConfig(BaseModel):
    """How the synthetic benchmark samples playlists (evaluation/playlists.py)."""

    seed: int = 42
    min_size: int = Field(default=20, ge=2)
    max_size: int = 50
    seed_fraction: float = Field(default=0.5, gt=0, lt=1)
    # Within-genre sampling weight: (1 + popularity)^popularity_bias * mood_kernel. With
    # popularity_bias=0 and mood_bandwidth=None, tracks are sampled uniformly within a genre.
    popularity_bias: float = Field(default=1.0, ge=0)
    mood_bandwidth: float | None = Field(default=1.0, gt=0)
    mood_features: list[str] = Field(
        default_factory=lambda: ["energy", "valence", "danceability", "acousticness"]
    )
    strategies: dict[str, float] = Field(
        default_factory=lambda: {"single_genre": 0.5, "multi_genre": 0.5}
    )
    splits: dict[str, int] = Field(
        default_factory=lambda: {"train": 5000, "val": 1000, "test": 1000}
    )

    @model_validator(mode="after")
    def _check(self) -> PlaylistConfig:
        if self.max_size < self.min_size:
            raise ValueError("max_size must be >= min_size")
        if not self.strategies or any(w < 0 for w in self.strategies.values()):
            raise ValueError("strategies must be a non-empty mapping of non-negative weights")
        return self


class RealPlaylistConfig(BaseModel):
    """Which real playlists make the benchmark, and how they are split (data/real_playlists.py).

    Sizes count songs found in the catalog; `max_tracks` counts every track in the source
    playlist, to leave out whole-library dumps.
    """

    seed: int = 42
    min_size: int = Field(default=20, ge=2)
    max_size: int = 100
    max_tracks: int | None = Field(default=500, gt=0)
    # Playlists overlapping an earlier one this much (Jaccard, catalog songs) are copies.
    max_overlap: float = Field(default=0.8, gt=0, le=1)
    seed_fraction: float = Field(default=0.5, gt=0, lt=1)
    # Share of users per split. Every playlist of a user lands in the same split.
    splits: dict[str, float] = Field(
        default_factory=lambda: {"train": 0.7, "val": 0.15, "test": 0.15}
    )

    @model_validator(mode="after")
    def _check(self) -> RealPlaylistConfig:
        if self.max_size < self.min_size:
            raise ValueError("max_size must be >= min_size")
        if not self.splits or any(w <= 0 for w in self.splits.values()):
            raise ValueError("splits must map split names to positive shares")
        if abs(sum(self.splits.values()) - 1) > 1e-9:
            raise ValueError("split shares must sum to 1")
        return self


class ComponentSpec(BaseModel):
    """A pluggable component: `type` selects the class, `params` go to its constructor."""

    type: str
    params: dict[str, Any] = Field(default_factory=dict)


class PipelineSpec(BaseModel):
    generators: list[ComponentSpec] = Field(min_length=1)
    ranker: ComponentSpec = Field(default_factory=lambda: ComponentSpec(type="rrf"))
    candidates_per_generator: int = Field(default=500, gt=0)


class EvalConfig(BaseModel):
    split: str = "val"
    ks: list[int] = Field(default_factory=lambda: [10, 50, 100], min_length=1)
    output_dir: Path = Path("artifacts/eval")


class Config(BaseModel):
    data: DataConfig = Field(default_factory=DataConfig)
    features: FeatureConfig
    playlists: PlaylistConfig = Field(default_factory=PlaylistConfig)
    real_playlists: RealPlaylistConfig = Field(default_factory=RealPlaylistConfig)
    evaluation: EvalConfig = Field(default_factory=EvalConfig)
    pipelines: dict[str, PipelineSpec]


def load_config(path: Path) -> Config:
    with open(path) as f:
        return Config.model_validate(yaml.safe_load(f))
