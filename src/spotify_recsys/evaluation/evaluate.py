"""Run a pipeline over a playlist split and aggregate metrics."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from spotify_recsys.evaluation import metrics as M
from spotify_recsys.evaluation.playlists import EvalPlaylist
from spotify_recsys.pipeline import RecommendationPipeline

# Per-playlist descriptors, kept out of the averaged metrics.
ID_COLUMNS = ("playlist_id", "strategy", "n_seeds", "n_holdout")


@dataclass
class EvalResult:
    pipeline: str
    split: str
    ks: list[int]
    summary: dict[str, float]
    by_strategy: dict[str, dict[str, float]]
    per_playlist: pd.DataFrame = field(repr=False)
    spec: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pipeline": self.pipeline,
            "split": self.split,
            "n_playlists": len(self.per_playlist),
            "ks": self.ks,
            "summary": self.summary,
            "by_strategy": self.by_strategy,
            "spec": self.spec,
        }


def evaluate_pipeline(
    name: str,
    pipeline: RecommendationPipeline,
    playlists: Sequence[EvalPlaylist],
    ks: Sequence[int],
    split: str,
    spec: dict[str, Any] | None = None,
) -> EvalResult:
    catalog = pipeline.catalog
    ks = sorted(ks)
    max_k, k_small = ks[-1], ks[0]

    rows, rec_lists = [], []
    for pl in playlists:
        start = time.perf_counter()
        recs = [r.track_id for r in pipeline.recommend(pl.seed_ids, k=max_k)]
        latency_ms = (time.perf_counter() - start) * 1e3

        # Match at the song level: any release of a held-out song is a hit.
        rec_songs = catalog.song_codes[catalog.to_indices(recs)].tolist()
        relevant = set(catalog.song_codes[catalog.to_indices(pl.holdout_ids)].tolist())
        row: dict[str, Any] = {
            "playlist_id": pl.playlist_id,
            "strategy": pl.strategy,
            "n_seeds": len(pl.seed_ids),
            "n_holdout": len(pl.holdout_ids),
        }
        for k in ks:
            row[f"recall@{k}"] = M.recall_at_k(rec_songs, relevant, k)
            row[f"precision@{k}"] = M.precision_at_k(rec_songs, relevant, k)
            row[f"ndcg@{k}"] = M.ndcg_at_k(rec_songs, relevant, k)
            row[f"hit_rate@{k}"] = M.hit_rate_at_k(rec_songs, relevant, k)
        row["r_precision"] = M.r_precision(rec_songs, relevant)
        row["mrr"] = M.reciprocal_rank(rec_songs, relevant)

        top_idx = catalog.to_indices(recs[:k_small])
        # Fixed reference space, so diversity is comparable across feature variants.
        row[f"diversity@{k_small}"] = M.intra_list_diversity(catalog.reference_features[top_idx])
        row[f"popularity@{k_small}"] = (
            float(catalog.popularity[top_idx].mean()) if len(top_idx) else float("nan")
        )
        row["latency_ms"] = latency_ms
        rows.append(row)
        rec_lists.append(recs)

    df = pd.DataFrame(rows)
    metric_cols = [c for c in df.columns if c not in ID_COLUMNS]
    summary = {k: float(v) for k, v in df[metric_cols].mean().items()}
    summary["latency_p95_ms"] = float(df["latency_ms"].quantile(0.95))
    summary[f"coverage@{max_k}"] = M.catalog_coverage(rec_lists, len(catalog))
    by_strategy = df.groupby("strategy")[metric_cols].mean().to_dict(orient="index")
    return EvalResult(name, split, ks, summary, by_strategy, df, spec or {})


def save_result(result: EvalResult, output_dir: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = output_dir / f"{stamp}_{result.split}_{result.pipeline}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "summary.json").write_text(json.dumps(result.to_dict(), indent=2, default=str))
    result.per_playlist.to_csv(run_dir / "per_playlist.csv", index=False)
    return run_dir


def headline_metrics(ks: Sequence[int]) -> list[str]:
    ks = sorted(ks)
    return [
        *(f"recall@{k}" for k in ks),
        f"ndcg@{ks[0]}",
        "r_precision",
        f"coverage@{ks[-1]}",
        f"diversity@{ks[0]}",
        f"popularity@{ks[0]}",
        "latency_p95_ms",
    ]


def comparison_table(results: Sequence[EvalResult], metrics: Sequence[str]) -> str:
    """Markdown table, one row per pipeline. Ready to paste into the README."""
    rows = [[r.pipeline, *(format_metric(r.summary.get(m)) for m in metrics)] for r in results]
    return markdown_table(["pipeline", *metrics], rows)


def strategy_table(results: Sequence[EvalResult], metric: str) -> str:
    """Markdown table of one metric broken down by playlist strategy."""
    strategies = sorted({s for r in results for s in r.by_strategy})
    rows = [
        [r.pipeline, *(format_metric(r.by_strategy.get(s, {}).get(metric)) for s in strategies)]
        for r in results
    ]
    return markdown_table([f"{metric} by strategy", *strategies], rows)


def format_metric(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.1f}" if abs(value) >= 10 else f"{value:.4f}"


def markdown_table(
    header: Sequence[str], rows: Sequence[Sequence[str]], label_columns: int = 1
) -> str:
    """Markdown table; the first `label_columns` are left-aligned, the rest right-aligned."""
    align = ["---"] * label_columns + ["---:"] * (len(header) - label_columns)
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)
