"""Two-stage recommendation pipeline: candidate generation, then ranking."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeVar

from spotify_recsys.candidates import (
    CandidateGenerator,
    ContentKNNGenerator,
    GenrePopularityGenerator,
    PopularityGenerator,
)
from spotify_recsys.catalog import Catalog
from spotify_recsys.config import ComponentSpec, PipelineSpec
from spotify_recsys.ranking import Ranker, ReciprocalRankFusionRanker

GENERATORS: dict[str, type[CandidateGenerator]] = {
    cls.name: cls for cls in (PopularityGenerator, GenrePopularityGenerator, ContentKNNGenerator)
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
        """Continue a playlist. Never returns the seeds or other releases of the same songs."""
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
        top = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        return [
            Recommendation(str(self.catalog.track_ids[i]), float(s), tuple(sources[i]))
            for i, s in top
        ]


def build_pipeline(spec: PipelineSpec, catalog: Catalog) -> RecommendationPipeline:
    generators = [_build(GENERATORS, g) for g in spec.generators]
    ranker = _build(RANKERS, spec.ranker)
    return RecommendationPipeline(generators, ranker, spec.candidates_per_generator).fit(catalog)


def _build(registry: dict[str, type[T]], spec: ComponentSpec) -> T:
    if spec.type not in registry:
        raise ValueError(f"Unknown component type {spec.type!r}; choose from {sorted(registry)}")
    return registry[spec.type](**spec.params)
