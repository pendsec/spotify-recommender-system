import json

import pytest
import yaml
from conftest import ROOT
from typer.testing import CliRunner

from spotify_recsys.cli import app
from spotify_recsys.config import ComponentSpec, PipelineSpec
from spotify_recsys.evaluation.evaluate import (
    comparison_table,
    evaluate_pipeline,
    headline_metrics,
    save_result,
)
from spotify_recsys.evaluation.playlists import PlaylistSampler
from spotify_recsys.pipeline import build_pipeline

KS = [5, 10]


@pytest.fixture
def results(catalog, playlist_config):
    playlists = PlaylistSampler(catalog, playlist_config).sample(20, "val")
    out = {}
    for name in ("popularity", "content_knn"):
        pipeline = build_pipeline(PipelineSpec(generators=[ComponentSpec(type=name)]), catalog)
        out[name] = evaluate_pipeline(name, pipeline, playlists, KS, "val")
    return out


def test_evaluate_pipeline(results):
    knn, pop = results["content_knn"], results["popularity"]
    assert len(knn.per_playlist) == 20
    for metric in headline_metrics(KS):
        assert metric in knn.summary
    assert set(knn.by_strategy) <= {"single_genre", "multi_genre"}
    assert 0.0 <= knn.summary["ndcg@5"] <= 1.0
    # On well-separated genre clusters, content retrieval should beat global popularity.
    assert knn.summary["recall@10"] > pop.summary["recall@10"]


def test_comparison_table_and_save(tmp_path, results):
    table = comparison_table(list(results.values()), headline_metrics(KS))
    assert len(table.splitlines()) == 2 + len(results)
    run_dir = save_result(results["content_knn"], tmp_path)
    assert json.loads((run_dir / "summary.json").read_text())["n_playlists"] == 20


def test_cli_end_to_end(tmp_path, raw):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    raw.to_csv(raw_dir / "dataset.csv", index=False)

    config = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
    config["data"] = {"raw_dir": str(raw_dir), "processed_dir": str(tmp_path / "processed")}
    config["playlists"].update(min_size=6, max_size=12, splits={"val": 10})
    config["evaluation"].update(ks=KS, output_dir=str(tmp_path / "eval"))
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))

    runner = CliRunner()
    commands = [
        ["preprocess"],
        ["make-playlists"],
        ["evaluate"],
        ["recommend", "jazz-02", "jazz-03", "-k", "3"],
        ["search", "techno"],
    ]
    for args in commands:
        result = runner.invoke(app, [*args, "--config", str(config_path)])
        assert result.exit_code == 0, f"{args}: {result.output}"
        if args == ["evaluate"]:
            assert all(f"| {name} |" in result.stdout for name in config["pipelines"])
