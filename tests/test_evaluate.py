import json

import pandas as pd
import pytest
import yaml
from conftest import ROOT
from typer.testing import CliRunner

from spotify_recsys.cli import app
from spotify_recsys.config import ComponentSpec, PipelineSpec, load_config
from spotify_recsys.evaluation.evaluate import (
    comparison_table,
    evaluate_pipeline,
    headline_metrics,
    save_result,
)
from spotify_recsys.evaluation.playlists import EvalPlaylist, PlaylistSampler, load_playlists
from spotify_recsys.experiments import _Benchmarks, load_sweep, run_sweep, sweep_frame
from spotify_recsys.pipeline import Recommendation, build_pipeline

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


class FixedPipeline:
    """Stub that always recommends the same tracks."""

    def __init__(self, catalog, track_ids):
        self.catalog = catalog
        self.track_ids = track_ids

    def recommend(self, seed_ids, k):
        return [Recommendation(t, 1.0, ("stub",)) for t in self.track_ids[:k]]


def test_another_release_of_a_held_out_song_is_a_hit(catalog):
    playlist = EvalPlaylist("p", "single_genre", ("rock",), ("rock-02",), ("rock-01", "rock-03"))
    stub = FixedPipeline(catalog, ["rock-01-single", "jazz-02"])
    result = evaluate_pipeline("stub", stub, [playlist], [1, 2], "val")
    assert result.summary["recall@1"] == 0.5
    assert result.summary["precision@2"] == 0.5
    assert result.per_playlist.loc[0, ["n_seeds", "n_holdout"]].tolist() == [1, 2]
    assert "n_seeds" not in result.summary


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
    config["playlists"].update(min_size=6, max_size=12, splits={"train": 10, "val": 10})
    config["evaluation"].update(ks=KS, output_dir=str(tmp_path / "eval"))
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    experiment = {
        "name": "smoke",
        "base": str(config_path),
        "pipelines": ["genre_content"],
        "variants": {"plain": {}, "rca": {"features.projection": "rca"}},
        "grid": {"playlists.mood_bandwidth": [1.0, None]},  # 1.0 = on disk; None = re-sampled
        "output_dir": str(tmp_path / "sweeps"),
    }
    experiment_path = tmp_path / "experiment.yaml"
    experiment_path.write_text(yaml.safe_dump(experiment))

    runner = CliRunner()
    commands = [
        ["preprocess"],
        ["make-playlists"],
        ["evaluate"],
        ["recommend", "jazz-02", "jazz-03", "-k", "3"],
        ["candidates", "-p", "genre_content", "-p", "same_artist", "--n", "5", "--n", "10"],
        ["search", "techno"],
    ]
    for args in commands:
        result = runner.invoke(app, [*args, "--config", str(config_path)])
        assert result.exit_code == 0, f"{args}: {result.output}"
        if args == ["evaluate"]:
            assert all(f"| {name} |" in result.stdout for name in config["pipelines"])

    result = runner.invoke(app, ["sweep", str(experiment_path)])
    assert result.exit_code == 0, result.output
    for label in ("plain mood_bandwidth=1.0", "rca mood_bandwidth=None"):
        assert f"| {label} | genre_content |" in result.stdout
    assert list((tmp_path / "sweeps").glob("*_smoke/results.csv"))

    # Parallel sweeps give the same results as sequential ones (latency aside).
    spec = load_sweep(experiment_path)
    sequential, parallel = (sweep_frame(run_sweep(spec, jobs=j)) for j in (1, 2))
    timing = [c for c in sequential.columns if "latency" in c]
    pd.testing.assert_frame_equal(sequential.drop(columns=timing), parallel.drop(columns=timing))

    # Re-sampling with the base settings reproduces the playlists on disk exactly.
    base = load_config(config_path)
    assert _Benchmarks(base)._sample(base, "val") == load_playlists(base.data.playlists_path("val"))

    # A learned metric can't be evaluated on the playlists it was fit on.
    result = runner.invoke(app, ["evaluate", "--split", "train", "--config", str(config_path)])
    assert result.exit_code != 0 and "evaluate on another split" in result.output


def test_cli_real_benchmark(tmp_path, raw):
    from test_real_playlists import playlist_rows, song, write_zip

    from spotify_recsys.data.real_playlists import COLUMNS

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    raw.to_csv(raw_dir / "dataset.csv", index=False)
    # 16 users with one playlist each: 6 songs from one genre, drawn deterministically.
    rows = [
        r
        for u in range(16)
        for r in playlist_rows(
            f"user{u}",
            f"mix {u}",
            [song(["jazz", "rock", "techno"][u % 3], 2 + (u + 5 * j) % 30) for j in range(6)],
        )
    ]
    write_zip(raw_dir / "spotify_playlists.zip", pd.DataFrame(rows, columns=COLUMNS))

    config = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
    config["data"] = {
        "raw_dir": str(raw_dir),
        "processed_dir": str(tmp_path / "processed"),
        "benchmark": "real",
    }
    config["real_playlists"].update(min_size=4, max_size=12, splits={"train": 0.5, "val": 0.5})
    config["evaluation"].update(ks=KS, output_dir=str(tmp_path / "eval"))
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))

    runner = CliRunner()
    commands = [
        ["preprocess"],
        ["make-playlists"],
        ["evaluate", "-p", "genre_content", "-p", "artist_hybrid"],
        ["candidates", "-p", "genre_content", "-p", "same_artist", "--n", "5"],
    ]
    for args in commands:
        result = runner.invoke(app, [*args, "--config", str(config_path)])
        assert result.exit_code == 0, f"{args}: {result.output}"
    processed = tmp_path / "processed"
    assert (processed / "real_playlist_tracks.parquet").exists()
    train, val = (
        load_playlists(processed / f"real_playlists_{s}.parquet") for s in ("train", "val")
    )
    assert train and val
    assert not {p.playlist_id.split("/")[0] for p in train} & {
        p.playlist_id.split("/")[0] for p in val
    }

    # The synthetic benchmark isn't built in this project, and the error says how to build it.
    result = runner.invoke(
        app, ["evaluate", "--benchmark", "synthetic", "--config", str(config_path)]
    )
    assert result.exit_code != 0 and "make-playlists --benchmark synthetic" in result.output

    experiment = {
        "name": "real",
        "base": str(config_path),
        "benchmark": "real",
        "pipelines": ["genre_content"],
        "variants": {"plain": {"features.projection": "none"}, "kissme": {}},
        "output_dir": str(tmp_path / "sweeps"),
    }
    experiment_path = tmp_path / "experiment.yaml"
    experiment_path.write_text(yaml.safe_dump(experiment))
    result = runner.invoke(app, ["sweep", str(experiment_path)])
    assert result.exit_code == 0, result.output
    assert "| kissme | genre_content |" in result.stdout

    # Sampler settings can't vary on real playlists.
    experiment["grid"] = {"playlists.popularity_bias": [0.0, 1.0]}
    experiment_path.write_text(yaml.safe_dump(experiment))
    result = runner.invoke(app, ["sweep", str(experiment_path)])
    assert result.exit_code != 0 and "only apply to the synthetic benchmark" in result.output
