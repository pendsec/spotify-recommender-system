"""Typed, validated project configuration loaded from YAML (see configs/default.yaml).

Relative paths are resolved against the current working directory, so run the CLI from the
repo root.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, model_validator


class DataConfig(BaseModel):
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    raw_filename: str = "dataset.csv"

    @property
    def raw_path(self) -> Path:
        return self.raw_dir / self.raw_filename

    @property
    def tracks_path(self) -> Path:
        return self.processed_dir / "tracks.parquet"

    def playlists_path(self, split: str) -> Path:
        return self.processed_dir / f"playlists_{split}.parquet"


class FeatureConfig(BaseModel):
    audio_columns: list[str] = Field(min_length=1)


class PlaylistConfig(BaseModel):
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
    evaluation: EvalConfig = Field(default_factory=EvalConfig)
    pipelines: dict[str, PipelineSpec]


def load_config(path: Path) -> Config:
    with open(path) as f:
        return Config.model_validate(yaml.safe_load(f))
