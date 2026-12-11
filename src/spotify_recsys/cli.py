"""Command-line entry point: `recsys --help`."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from spotify_recsys.catalog import Catalog
from spotify_recsys.config import Config, load_config

app = typer.Typer(
    help="Spotify playlist-continuation recommender.", no_args_is_help=True, add_completion=False
)

ConfigOption = Annotated[Path, typer.Option("--config", "-c", help="YAML config file.")]
DEFAULT_CONFIG = Path("configs/default.yaml")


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


@app.command("make-playlists")
def make_playlists(config: ConfigOption = DEFAULT_CONFIG) -> None:
    """Sample the synthetic train/val/test playlist benchmark."""
    from spotify_recsys.evaluation.playlists import PlaylistSampler, save_playlists

    cfg = load_config(config)
    _require_tracks(cfg)
    # The sampler uses genres, popularity, and raw mood columns, never the model features, so
    # a plain catalog is enough (and learned features would need these playlists to exist).
    catalog = Catalog.load(cfg.data.tracks_path, cfg.features.audio_columns)
    sampler = PlaylistSampler(catalog, cfg.playlists)
    for split, n in cfg.playlists.splits.items():
        path = cfg.data.playlists_path(split)
        save_playlists(sampler.sample(n, split), path)
        typer.echo(f"{split:>6}: {n:,} playlists -> {path}")


@app.command()
def evaluate(
    pipeline: Annotated[
        list[str] | None,
        typer.Option("--pipeline", "-p", help="Pipeline name from the config (repeatable)."),
    ] = None,
    split: Annotated[str | None, typer.Option(help="Playlist split. Default: from config.")] = None,
    limit: Annotated[int | None, typer.Option(help="Only use the first N playlists.")] = None,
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
    from spotify_recsys.evaluation.playlists import load_playlists
    from spotify_recsys.pipeline import build_pipeline

    cfg = load_config(config)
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
    playlists_path = cfg.data.playlists_path(split)
    if not playlists_path.exists():
        raise typer.BadParameter(f"{playlists_path} not found; run `recsys make-playlists`")
    playlists = load_playlists(playlists_path)[:limit]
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
        typer.echo(f"{name}: done ({len(playlists):,} playlists) -> {run_dir}", err=True)
        results.append(result)

    ks = sorted(cfg.evaluation.ks)
    typer.echo(comparison_table(results, headline_metrics(ks)))
    typer.echo()
    typer.echo(strategy_table(results, f"recall@{ks[-1]}"))


@app.command()
def sweep(
    experiment: Annotated[Path, typer.Argument(help="Experiment YAML (configs/experiments/).")],
    split: Annotated[str | None, typer.Option(help="Override the experiment's split.")] = None,
    limit: Annotated[int | None, typer.Option(help="Only use the first N playlists.")] = None,
) -> None:
    """Evaluate pipelines under config variants and print a comparison table."""
    from spotify_recsys.evaluation.evaluate import headline_metrics
    from spotify_recsys.experiments import load_sweep, run_sweep, save_sweep, sweep_table

    spec = load_sweep(experiment)
    overrides = {"split": split, "limit": limit}
    spec = spec.model_copy(update={k: v for k, v in overrides.items() if v is not None})
    base = load_config(spec.base)
    _require_tracks(base)
    try:
        runs = run_sweep(spec, progress=lambda msg: typer.echo(msg, err=True))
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
