import pytest
from conftest import ROOT

from spotify_recsys.experiments import SweepSpec, expand, set_path

DEFAULT = ROOT / "configs" / "default.yaml"
BANDWIDTH = "pipelines.genre_content.generators.0.params.bandwidth"


def test_set_path_walks_dicts_and_lists():
    config = {"a": {"b": [{"c": 1}]}}
    set_path(config, "a.b.0.c", 2)
    set_path(config, "a.new.x", 3)
    assert config == {"a": {"b": [{"c": 2}], "new": {"x": 3}}}


def test_expand_crosses_variants_with_the_grid():
    spec = SweepSpec(
        name="t",
        base=DEFAULT,
        pipelines=["genre_content"],
        variants={
            "plain": {"features.projection": "none"},
            "whiten": {"features.projection": "whiten"},
        },
        grid={BANDWIDTH: [0.5, 1.0]},
    )
    runs = list(expand(spec))
    assert [label for label, _ in runs] == [
        "plain bandwidth=0.5",
        "plain bandwidth=1.0",
        "whiten bandwidth=0.5",
        "whiten bandwidth=1.0",
    ]
    _, config = runs[3]
    assert config.features.projection == "whiten"
    assert config.pipelines["genre_content"].generators[0].params["bandwidth"] == 1.0


def test_expand_labels_without_a_grid():
    spec = SweepSpec(name="t", base=DEFAULT, pipelines=["genre_content"])
    assert [label for label, _ in expand(spec)] == ["base"]


def test_playlist_settings_cant_vary_in_a_sweep():
    spec = SweepSpec(
        name="t", base=DEFAULT, pipelines=["genre_content"], grid={"playlists.min_size": [10, 20]}
    )
    with pytest.raises(ValueError, match="can't vary"):
        list(expand(spec))
