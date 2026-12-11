import numpy as np
import pytest
from conftest import AUDIO, ROOT

from spotify_recsys.candidates import ContentKNNGenerator, GenrePopularityGenerator
from spotify_recsys.candidates.base import Candidate
from spotify_recsys.config import ComponentSpec, PipelineSpec, load_config
from spotify_recsys.pipeline import RecommendationPipeline, build_pipeline
from spotify_recsys.ranking import ReciprocalRankFusionRanker


@pytest.fixture
def hybrid(catalog):
    generators = [ContentKNNGenerator(), GenrePopularityGenerator()]
    return RecommendationPipeline(generators, ReciprocalRankFusionRanker(), 50).fit(catalog)


def test_recommend_excludes_seeds_and_rereleases(hybrid):
    seeds = ["rock-01", "rock-02", "rock-03"]
    recs = hybrid.recommend(seeds, k=20)
    ids = [r.track_id for r in recs]
    assert len(ids) == len(set(ids)) == 20
    assert not set(ids) & {*seeds, "rock-01-single"}
    scores = [r.score for r in recs]
    assert scores == sorted(scores, reverse=True)
    assert any(len(r.sources) == 2 for r in recs)  # both generators retrieved some tracks


def test_recommend_returns_each_song_once(hybrid):
    # rock-01 and rock-01-single are two releases of one song; only one may be recommended.
    recs = hybrid.recommend(["jazz-02", "jazz-03"], k=1000)
    songs = hybrid.catalog.song_codes[hybrid.catalog.to_indices([r.track_id for r in recs])]
    assert len(songs) == len(set(songs))
    assert len({"rock-01", "rock-01-single"} & {r.track_id for r in recs}) == 1


def test_recommend_unknown_track(hybrid):
    with pytest.raises(KeyError, match="nope"):
        hybrid.recommend(["nope"])


def test_rrf_rewards_agreement_between_sources():
    candidates = [Candidate(1, 0.9, 0, "a"), Candidate(2, 0.8, 1, "a"), Candidate(2, 5.0, 0, "b")]
    scores = ReciprocalRankFusionRanker(k=60).score(np.array([], dtype=int), candidates)
    assert scores[1] == pytest.approx(1 / 61)
    assert scores[2] == pytest.approx(1 / 62 + 1 / 61)


def test_default_config_pipelines_build(catalog):
    config = load_config(ROOT / "configs" / "default.yaml")
    assert config.features.audio_columns == AUDIO
    for name, spec in config.pipelines.items():
        recs = build_pipeline(spec, catalog).recommend(["jazz-02", "jazz-03"], k=5)
        assert len(recs) == 5, name


def test_build_pipeline_rejects_unknown_component(catalog):
    spec = PipelineSpec(generators=[ComponentSpec(type="nope")])
    with pytest.raises(ValueError, match="Unknown component type"):
        build_pipeline(spec, catalog)
