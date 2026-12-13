"""Candidate-stage evaluation: how much of the answer does retrieval put in front of the ranker?

The ranker can only reorder what the generators return, so the recall of the candidate pool caps
the final recall. For each playlist, every generator retrieves its top n tracks (seeds and their
re-releases excluded) at several budgets n. Recall is measured on songs, like the end-to-end
evaluation:

- per generator, at each budget,
- for the union of all generators' top n (the pool a ranker would score),
- for the union without each generator, at the largest budget: what that generator adds.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from spotify_recsys.candidates.base import CandidateGenerator
from spotify_recsys.catalog import Catalog
from spotify_recsys.evaluation.evaluate import format_metric, markdown_table
from spotify_recsys.evaluation.playlists import EvalPlaylist

UNION = "union"


@dataclass
class CandidateReport:
    split: str
    ns: list[int]
    labels: list[str]
    per_playlist: pd.DataFrame = field(repr=False)
    latency_ms: dict[str, list[float]] = field(repr=False)

    def summary(self) -> pd.DataFrame:
        """One row per generator plus the union: recall@n, pool size, what it adds, latency."""
        n_max = self.ns[-1]
        df = self.per_playlist
        rows = {}
        for label in [*self.labels, UNION]:
            row = {f"recall@{n}": df[f"{label}:recall@{n}"].mean() for n in self.ns}
            row["candidates"] = df[f"{label}:size@{n_max}"].mean()
            if label != UNION:
                row[f"adds@{n_max}"] = (df[f"{UNION}:recall@{n_max}"] - df[f"-{label}"]).mean()
                row["p95 ms"] = float(np.percentile(self.latency_ms[label], 95))
            rows[label] = row
        return pd.DataFrame(rows).T

    def table(self) -> str:
        """Markdown version of `summary`, ready to paste into the README."""
        summary = self.summary()
        rows = [
            [label, *(format_metric(v) if pd.notna(v) else "-" for v in summary.loc[label])]
            for label in summary.index
        ]
        return markdown_table(["generator", *summary.columns], rows)


def evaluate_candidates(
    generators: Sequence[tuple[str, CandidateGenerator]],
    catalog: Catalog,
    playlists: Sequence[EvalPlaylist],
    ns: Sequence[int],
    split: str,
) -> CandidateReport:
    """Retrieve with every (label, fitted generator) for every playlist and measure recall."""
    ns = sorted(ns)
    n_max = ns[-1]
    labels = [label for label, _ in generators]
    if len(set(labels)) != len(labels):
        raise ValueError(f"generator labels must be unique, got {labels}")
    latency: dict[str, list[float]] = {label: [] for label in labels}
    rows = []
    for playlist in playlists:
        seeds = catalog.to_indices(playlist.seed_ids)
        exclude = catalog.exclusion_mask(seeds)
        held_out = set(catalog.song_codes[catalog.to_indices(playlist.holdout_ids)].tolist())
        row: dict[str, object] = {
            "playlist_id": playlist.playlist_id,
            "strategy": playlist.strategy,
        }

        retrieved: dict[str, np.ndarray] = {}
        for label, generator in generators:
            start = time.perf_counter()
            candidates = generator.generate(seeds, n_max, exclude)
            latency[label].append((time.perf_counter() - start) * 1e3)
            retrieved[label] = np.array([c.idx for c in candidates], dtype=np.int64)

        for n in ns:
            pool = [retrieved[label][:n] for label in labels]
            for label, tracks in zip(labels, pool, strict=True):
                row[f"{label}:recall@{n}"] = _recall(catalog, tracks, held_out)
                row[f"{label}:size@{n}"] = len(tracks)
            union = np.unique(np.concatenate(pool))
            row[f"{UNION}:recall@{n}"] = _recall(catalog, union, held_out)
            row[f"{UNION}:size@{n}"] = len(union)
        for label in labels:
            others = [retrieved[other][:n_max] for other in labels if other != label]
            row[f"-{label}"] = (
                _recall(catalog, np.unique(np.concatenate(others)), held_out) if others else 0.0
            )
        rows.append(row)
    return CandidateReport(split, ns, labels, pd.DataFrame(rows), latency)


def _recall(catalog: Catalog, tracks: np.ndarray, held_out: set[int]) -> float:
    """Share of held-out songs among the songs of `tracks`."""
    return len(held_out.intersection(catalog.song_codes[tracks].tolist())) / len(held_out)
