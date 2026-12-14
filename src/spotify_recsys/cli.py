"""Command-line entry point: `recsys --help`."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from spotify_recsys.catalog import Catalog
from spotify_recsys.config import Benchmark, Config, load_config

app = typer.Typer(
    help="Spotify playlist-continuation recommender.", no_args_is_help=True, add_completion=False
)

ConfigOption = Annotated[Path, typer.Option("--config", "-c", help="YAML config file.")]
BenchmarkOption = Annotated[
    Benchmark | None,
    typer.Option(help="Playlists to fit on and evaluate against. Default: from config."),
]
DEFAULT_CONFIG = Path("configs/default.yaml")


def _config(path: Path, benchmark: Benchmark | None = None) -> Config:
    """Load the config, optionally switching benchmark."""
    cfg = load_config(path)
    if benchmark is not None:
        cfg.data.benchmark = benchmark
    return cfg


def _load_playlists(cfg: Config, split: str, limit: int | None = None) -> list:
    from spotify_recsys.evaluation.playlists import load_playlists

    path = cfg.data.playlists_path(split)
    if not path.exists():
        raise typer.BadParameter(f"{path} not found; {cfg.data.make_playlists_hint}")
    return load_playlists(path)[:limit]


def _load_catalog(cfg: Config) -> Catalog:
    """Catalog with features encoded as configured (learned ones need the train playlists)."""
    from spotify_recsys.pipeline import load_catalog

    _require_tracks(cfg)
    try:
        return load_catalog(cfg)
    except FileNotFoundError as e:
        raise typer.BadParameter(str(e)) from None


def _require_tracks(cfg: Config) -> None:
    if not cfg.data.tracks_path.exists():
        raise typer.BadParameter(f"{cfg.data.tracks_path} not found; run `recsys preprocess`")


@app.command()
def download(config: ConfigOption = DEFAULT_CONFIG, force: bool = False) -> None:
    """Download the raw CSV from Kaggle into data/raw/."""
    from spotify_recsys.data.download import download_dataset

    cfg = load_config(config)
    typer.echo(f"Raw data at {download_dataset(cfg.data.raw_path, force=force)}")


@app.command()
def preprocess(config: ConfigOption = DEFAULT_CONFIG) -> None:
    """Clean the raw CSV into data/processed/tracks.parquet (one row per track)."""
    from spotify_recsys.data.preprocess import run_preprocess

    cfg = load_config(config)
    stats = run_preprocess(cfg.data.raw_path, cfg.data.tracks_path)
    for key, value in stats.items():
        typer.echo(f"{key:>20}: {value:,}")
    typer.echo(f"Wrote {cfg.data.tracks_path}")


@app.command("download-playlists")
def download_playlists(config: ConfigOption = DEFAULT_CONFIG, force: bool = False) -> None:
    """Download the real playlists (Spotify Playlists dataset, Zenodo) into data/raw/."""
    from spotify_recsys.data.real_playlists import download_playlists as download

    cfg = load_config(config)
    typer.echo(f"Raw playlists at {download(cfg.data.raw_playlists_path, force=force)}")


@app.command("make-playlists")
def make_playlists(
    benchmark: BenchmarkOption = None, config: ConfigOption = DEFAULT_CONFIG
) -> None:
    """Build the train/val/test playlists: sampled (synthetic) or matched to the catalog (real)."""
    from spotify_recsys.evaluation.playlists import PlaylistSampler, save_playlists

    cfg = _config(config, benchmark)
    _require_tracks(cfg)
    # Neither benchmark uses the model features, so a plain catalog is enough (and learned
    # features would need these playlists to exist).
    catalog = Catalog.load(cfg.data.tracks_path, cfg.features.audio_columns)
    if cfg.data.benchmark == "real":
        splits = _match_real_playlists(cfg, catalog)
    else:
        sampler = PlaylistSampler(catalog, cfg.playlists)
        splits = {s: sampler.sample(n, s) for s, n in cfg.playlists.splits.items()}
    for split, playlists in splits.items():
        path = cfg.data.playlists_path(split)
        save_playlists(playlists, path)
        typer.echo(f"{split:>6}: {len(playlists):,} playlists -> {path}")


def _match_real_playlists(cfg: Config, catalog: Catalog) -> dict:
    from spotify_recsys.data import real_playlists as real

    if not cfg.data.raw_playlists_path.exists():
        raise typer.BadParameter(
            f"{cfg.data.raw_playlists_path} not found; run `recsys download-playlists`"
        )
    rows = real.read_playlist_rows(cfg.data.raw_playlists_path)
    playlist_tracks = real.match_to_catalog(rows, catalog.tracks)
    table = real.playlist_table(playlist_tracks, cfg.real_playlists)
    playlist_tracks["split"] = playlist_tracks["playlist_id"].map(table["split"])
    playlist_tracks.to_parquet(cfg.data.playlist_tracks_path, index=False)

    typer.echo(
        f"{len(rows):,} rows, {rows['user_id'].nunique():,} users; "
        f"{len(playlist_tracks):,} (playlist, song) pairs in the catalog "
        f"-> {cfg.data.playlist_tracks_path}"
    )
    typer.echo(f"{len(table):,} playlists with a catalog song. Left out:")
    for reason, n in table["excluded"].value_counts().drop("", errors="ignore").items():
        typer.echo(f"{reason:>16}: {n:,}")
    return real.make_benchmark(playlist_tracks, catalog, cfg.real_playlists)


@app.command()
def evaluate(
    pipeline: Annotated[
        list[str] | None,
        typer.Option("--pipeline", "-p", help="Pipeline name from the config (repeatable)."),
    ] = None,
    split: Annotated[str | None, typer.Option(help="Playlist split. Default: from config.")] = None,
    limit: Annotated[int | None, typer.Option(help="Only use the first N playlists.")] = None,
    benchmark: BenchmarkOption = None,
    config: ConfigOption = DEFAULT_CONFIG,
) -> None:
    """Evaluate pipelines on a playlist split and print a comparison table."""
    from spotify_recsys.evaluation.evaluate import (
        comparison_table,
        evaluate_pipeline,
        headline_metrics,
        save_result,
        strategy_table,
    )
    from spotify_recsys.pipeline import build_pipeline

    cfg = _config(config, benchmark)
    split = split or cfg.evaluation.split
    names = pipeline or list(cfg.pipelines)
    unknown = sorted(set(names) - set(cfg.pipelines))
    if unknown:
        raise typer.BadParameter(f"Unknown pipeline(s) {unknown}; have {sorted(cfg.pipelines)}")

    from spotify_recsys.pipeline import check_no_leakage

    try:
        check_no_leakage(cfg, split)
    except ValueError as e:
        raise typer.BadParameter(str(e)) from None
    playlists = _load_playlists(cfg, split, limit)
    catalog = _load_catalog(cfg)

    results = []
    for name in names:
        spec = cfg.pipelines[name]
        result = evaluate_pipeline(
            name,
            build_pipeline(spec, catalog),
            playlists,
            cfg.evaluation.ks,
            split,
            spec=spec.model_dump(),
        )
        run_dir = save_result(result, cfg.evaluation.output_dir)
        typer.echo(
            f"{name}: done ({len(playlists):,} {cfg.data.benchmark} playlists) -> {run_dir}",
            err=True,
        )
        results.append(result)

    ks = sorted(cfg.evaluation.ks)
    typer.echo(comparison_table(results, headline_metrics(ks)))
    typer.echo()
    typer.echo(strategy_table(results, f"recall@{ks[-1]}"))


@app.command()
def candidates(
    pipeline: Annotated[
        list[str],
        typer.Option("--pipeline", "-p", help="Pipeline whose generators to include (repeatable)."),
    ],
    n: Annotated[
        list[int] | None, typer.Option("--n", help="Candidate budgets (repeatable).")
    ] = None,
    split: Annotated[str | None, typer.Option(help="Playlist split. Default: from config.")] = None,
    limit: Annotated[int | None, typer.Option(help="Only use the first N playlists.")] = None,
    benchmark: BenchmarkOption = None,
    config: ConfigOption = DEFAULT_CONFIG,
) -> None:
    """Measure candidate-pool recall per generator and for their union (the ranker's ceiling)."""
    from datetime import datetime

    from spotify_recsys.evaluation.candidates import evaluate_candidates
    from spotify_recsys.pipeline import build_pipeline, check_no_leakage

    cfg = _config(config, benchmark)
    split = split or cfg.evaluation.split
    unknown = sorted(set(pipeline) - set(cfg.pipelines))
    if unknown:
        raise typer.BadParameter(f"Unknown pipeline(s) {unknown}; have {sorted(cfg.pipelines)}")
    try:
        check_no_leakage(cfg, split)
    except ValueError as e:
        raise typer.BadParameter(str(e)) from None
    playlists = _load_playlists(cfg, split, limit)
    catalog = _load_catalog(cfg)

    generators = []
    for name in pipeline:
        built = build_pipeline(cfg.pipelines[name], catalog).generators
        for i, generator in enumerate(built):
            generators.append(
                (name if len(built) == 1 else f"{name}/{i}:{generator.name}", generator)
            )
    report = evaluate_candidates(generators, catalog, playlists, n or [100, 500, 1000, 2000], split)

    stamp = f"{datetime.now():%Y%m%d-%H%M%S}_{cfg.data.benchmark}_{split}"
    out = cfg.evaluation.output_dir.parent / "candidates" / stamp
    out.mkdir(parents=True, exist_ok=True)
    report.summary().to_csv(out / "summary.csv")
    report.per_playlist.to_csv(out / "per_playlist.csv", index=False)
    typer.echo(report.table())
    typer.echo(
        f"\n{len(playlists):,} {cfg.data.benchmark} {split} playlists; saved to {out}", err=True
    )


@app.command("index-bench")
def index_bench(
    k: Annotated[list[int] | None, typer.Option("--k", "-k", help="Neighbours per query.")] = None,
    ef: Annotated[
        list[int] | None, typer.Option("--ef", help="HNSW ef_search values (repeatable).")
    ] = None,
    split: Annotated[
        str | None, typer.Option(help="Playlists whose seeds are the queries.")
    ] = None,
    limit: Annotated[int, typer.Option(help="Use the seeds of the first N playlists.")] = 300,
    benchmark: BenchmarkOption = None,
    config: ConfigOption = DEFAULT_CONFIG,
) -> None:
    """Benchmark exact vs. HNSW nearest-neighbour search on the catalog's feature vectors."""
    import numpy as np

    from spotify_recsys.evaluation.evaluate import format_metric, markdown_table
    from spotify_recsys.index import benchmark_index

    cfg = _config(config, benchmark)
    split = split or cfg.evaluation.split
    playlists = _load_playlists(cfg, split, limit)
    catalog = _load_catalog(cfg)
    seeds = np.concatenate([catalog.to_indices(p.seed_ids) for p in playlists])
    queries = catalog.features[seeds]
    table = benchmark_index(catalog.features, queries, k or [10, 100], ef or [16, 32, 64, 128, 256])
    typer.echo(
        f"{len(catalog):,} vectors x {catalog.features.shape[1]} dims, {len(queries):,} queries"
    )
    rows = [[label, *(format_metric(v) for v in table.loc[label])] for label in table.index]
    typer.echo(markdown_table(["index", *table.columns], rows))


@app.command()
def sweep(
    experiment: Annotated[Path, typer.Argument(help="Experiment YAML (configs/experiments/).")],
    split: Annotated[str | None, typer.Option(help="Override the experiment's split.")] = None,
    limit: Annotated[int | None, typer.Option(help="Only use the first N playlists.")] = None,
    benchmark: Annotated[
        Benchmark | None, typer.Option(help="Override the experiment's benchmark.")
    ] = None,
    jobs: Annotated[
        int,
        typer.Option(
            "--jobs",
            "-j",
            help="Parallel worker processes (-1: all cores). Latency is only comparable with 1.",
        ),
    ] = 1,
) -> None:
    """Evaluate pipelines under config variants and print a comparison table."""
    from spotify_recsys.evaluation.evaluate import headline_metrics
    from spotify_recsys.experiments import load_sweep, run_sweep, save_sweep, sweep_table

    spec = load_sweep(experiment)
    overrides = {"split": split, "limit": limit, "benchmark": benchmark}
    spec = spec.model_copy(update={k: v for k, v in overrides.items() if v is not None})
    base = load_config(spec.base)
    _require_tracks(base)
    try:
        runs = run_sweep(spec, progress=lambda msg: typer.echo(msg, err=True), jobs=jobs)
    except (FileNotFoundError, ValueError) as e:
        raise typer.BadParameter(str(e)) from None
    table = sweep_table(runs, headline_metrics(base.evaluation.ks))
    out = save_sweep(spec, runs, table)
    typer.echo(table)
    typer.echo(f"\nSaved to {out}", err=True)


@app.command()
def recommend(
    track_ids: Annotated[list[str], typer.Argument(help="Seed track IDs (the playlist).")],
    pipeline: Annotated[str, typer.Option("--pipeline", "-p")] = "genre_content",
    k: Annotated[int, typer.Option("--k", "-k", help="Number of recommendations.")] = 10,
    config: ConfigOption = DEFAULT_CONFIG,
) -> None:
    """Recommend tracks to continue a playlist."""
    from spotify_recsys.pipeline import build_pipeline

    cfg = load_config(config)
    catalog = _load_catalog(cfg)
    if pipeline not in cfg.pipelines:
        raise typer.BadParameter(f"Unknown pipeline {pipeline!r}; have {sorted(cfg.pipelines)}")
    try:
        recs = build_pipeline(cfg.pipelines[pipeline], catalog).recommend(track_ids, k=k)
    except KeyError as e:
        raise typer.BadParameter(f"{e.args[0]} (find IDs with `recsys search`)") from None
    info = catalog.tracks.set_index("track_id").loc[[r.track_id for r in recs]]
    info = info.assign(score=[r.score for r in recs], sources=[",".join(r.sources) for r in recs])
    columns = ["track_name", "artists", "genres", "popularity", "score", "sources"]
    typer.echo(info[columns].to_string())


@app.command()
def search(query: str, limit: int = 10, config: ConfigOption = DEFAULT_CONFIG) -> None:
    """Find track IDs by case-insensitive substring match on track or artist name."""
    import pandas as pd

    cfg = load_config(config)
    tracks = pd.read_parquet(cfg.data.tracks_path)
    q = query.lower()
    hits = tracks[
        tracks["track_name"].str.lower().str.contains(q, regex=False)
        | tracks["artists"].str.lower().str.contains(q, regex=False)
    ]
    hits = hits.sort_values("popularity", ascending=False).head(limit)
    typer.echo(hits[["track_id", "track_name", "artists", "genres", "popularity"]].to_string())


if __name__ == "__main__":
    app()
