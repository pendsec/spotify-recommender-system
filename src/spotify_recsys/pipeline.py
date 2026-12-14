"""Two-stage recommendation pipeline: candidate generation, then ranking."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeVar

import numpy as np
import pandas as pd

from spotify_recsys.candidates import (
    CandidateGenerator,
    ContentKNNGenerator,
    GenreContentGenerator,
    GenrePopularityGenerator,
    PopularityGenerator,
    SameArtistGenerator,
)
from spotify_recsys.catalog import Catalog
from spotify_recsys.config import MAKE_PLAYLISTS_HINT, ComponentSpec, Config, PipelineSpec
from spotify_recsys.data.playlists import EvalPlaylist, load_playlists
from spotify_recsys.ranking import Ranker, ReciprocalRankFusionRanker

GENERATORS: dict[str, type[CandidateGenerator]] = {
    cls.name: cls
    for cls in (
        PopularityGenerator,
        GenrePopularityGenerator,
        ContentKNNGenerator,
        GenreContentGenerator,
        SameArtistGenerator,
    )
}
RANKERS: dict[str, type[Ranker]] = {"rrf": ReciprocalRankFusionRanker}

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class Recommendation:
    track_id: str
    score: float
    sources: tuple[str, ...]  # generators that retrieved this track


class RecommendationPipeline:
    def __init__(
        self,
        generators: Sequence[CandidateGenerator],
        ranker: Ranker,
        candidates_per_generator: int = 500,
    ):
        if not generators:
            raise ValueError("need at least one candidate generator")
        self.generators = list(generators)
        self.ranker = ranker
        self.candidates_per_generator = candidates_per_generator

    def fit(self, catalog: Catalog) -> RecommendationPipeline:
        self.catalog = catalog
        for generator in self.generators:
            generator.fit(catalog)
        self.ranker.fit(catalog)
        return self

    def recommend(self, seed_ids: Sequence[str], k: int = 10) -> list[Recommendation]:
        """Continue a playlist with k distinct songs, none of them a seed song.

        Excludes the seeds and every other release of them, and keeps only the best-scored
        release when several releases of one song are candidates.
        """
        seed_idx = self.catalog.to_indices(seed_ids)
        exclude = self.catalog.exclusion_mask(seed_idx)

        candidates = [
            c
            for generator in self.generators
            for c in generator.generate(seed_idx, self.candidates_per_generator, exclude)
        ]
        sources: dict[int, list[str]] = defaultdict(list)
        for c in candidates:
            sources[c.idx].append(c.source)

        scores = self.ranker.score(seed_idx, candidates)
        top: list[tuple[int, float]] = []
        seen_songs: set[int] = set()
        for idx, score in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0])):
            song = int(self.catalog.song_codes[idx])
            if song not in seen_songs:
                seen_songs.add(song)
                top.append((idx, score))
                if len(top) == k:
                    break
        return [
            Recommendation(str(self.catalog.track_ids[i]), float(s), tuple(sources[i]))
            for i, s in top
        ]


def load_catalog(config: Config, fit_playlists: Sequence[EvalPlaylist] | None = None) -> Catalog:
    """Load tracks and encode features as configured.

    Learned projections (rca, kissme) are fit on `fit_playlists`, which default to the
    `features.fit_split` playlists on disk. Never evaluate on the split they were fit on.
    """
    tracks = pd.read_parquet(config.data.tracks_path)
    groups = None
    if config.features.learned:
        if fit_playlists is None:
            path = config.data.playlists_path(config.features.fit_split)
            if not path.exists():
                raise FileNotFoundError(
                    f"projection {config.features.projection!r} learns from {path}; "
                    f"{MAKE_PLAYLISTS_HINT} first"
                )
            fit_playlists = load_playlists(path)
        groups = playlist_groups(tracks, fit_playlists)
    return Catalog.from_tracks(tracks, config.features, groups)


def check_no_leakage(config: Config, split: str) -> None:
    """Learned features must not be evaluated on the playlists they were fit on."""
    if config.features.learned and split == config.features.fit_split:
        raise ValueError(
            f"projection {config.features.projection!r} is fit on the {split!r} playlists; "
            "evaluate on another split"
        )


def playlist_groups(tracks: pd.DataFrame, playlists: Sequence[EvalPlaylist]) -> list[np.ndarray]:
    """Row positions of each playlist's tracks (seeds and holdout), for learned features."""
    index = pd.Index(tracks["track_id"])
    groups = (index.get_indexer([*p.seed_ids, *p.holdout_ids]) for p in playlists)
    return [g[g >= 0] for g in groups]


def build_pipeline(spec: PipelineSpec, catalog: Catalog) -> RecommendationPipeline:
    generators = [_build(GENERATORS, g) for g in spec.generators]
    ranker = _build(RANKERS, spec.ranker)
    return RecommendationPipeline(generators, ranker, spec.candidates_per_generator).fit(catalog)


def _build(registry: dict[str, type[T]], spec: ComponentSpec) -> T:
    if spec.type not in registry:
        raise ValueError(f"Unknown component type {spec.type!r}; choose from {sorted(registry)}")
    return registry[spec.type](**spec.params)
