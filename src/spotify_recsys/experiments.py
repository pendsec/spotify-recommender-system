"""Config sweeps: evaluate pipelines under many config variants on the same playlists.

An experiment file (see configs/experiments/) names a base config and the pipelines to run,
then lists changes to apply. Each change sets one config value by dotted path, e.g.
`features.projection` or `pipelines.genre_content.generators.0.params.bandwidth`:

- `variants`: named sets of changes, e.g. one per feature-engineering step.
- `grid`: paths mapped to lists of values. Every combination runs, for every variant.

`benchmark` (synthetic or real) applies to every run; leave it out to use the base config's.
On the synthetic benchmark, changes to `playlists.*` (sampler settings such as
`popularity_bias`) re-sample the playlists in memory with the same seeds, including the
training playlists that learned features are fit on. The files in data/processed are only
used for the base settings. Real playlists always come from data/processed.

Catalogs and playlists are cached, so a grid over pipeline parameters encodes features and
samples playlists once. Results go to artifacts/sweeps/<stamp>_<name>/ as CSV and a markdown
table.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from pydantic import BaseModel, Field

from spotify_recsys.catalog import Catalog
from spotify_recsys.config import Benchmark, Config, load_config
from spotify_recsys.evaluation.evaluate import (
    EvalResult,
    evaluate_pipeline,
    format_metric,
    markdown_table,
)
from spotify_recsys.evaluation.playlists import EvalPlaylist, PlaylistSampler, load_playlists
from spotify_recsys.pipeline import build_pipeline, check_no_leakage, load_catalog


class SweepSpec(BaseModel):
    name: str
    base: Path = Path("configs/default.yaml")
    split: str = "val"
    benchmark: Benchmark | None = None
    pipelines: list[str] = Field(min_length=1)
    variants: dict[str, dict[str, Any]] = Field(default_factory=lambda: {"base": {}})
    grid: dict[str, list[Any]] = Field(default_factory=dict)
    limit: int | None = None
    output_dir: Path = Path("artifacts/sweeps")


@dataclass
class SweepRun:
    variant: str
    pipeline: str
    result: EvalResult


def load_sweep(path: Path) -> SweepSpec:
    with open(path) as f:
        return SweepSpec.model_validate(yaml.safe_load(f))


def set_path(config: dict[str, Any], path: str, value: Any) -> None:
    """Set a nested value by dotted path. Integer parts index into lists."""
    *parents, last = path.split(".")
    node: Any = config
    for part in parents:
        node = node[int(part)] if isinstance(node, list) else node.setdefault(part, {})
    if isinstance(node, list):
        node[int(last)] = value
    else:
        node[last] = value


def expand(spec: SweepSpec) -> Iterator[tuple[str, Config]]:
    """Yield (label, config) for every variant x grid point."""
    base = yaml.safe_load(spec.base.read_text())
    if spec.benchmark is not None:
        set_path(base, "data.benchmark", spec.benchmark)
    paths = list(spec.grid)
    for name, changes in spec.variants.items():
        for values in itertools.product(*spec.grid.values()):
            config = _deepcopy(base)
            for path, value in [*changes.items(), *zip(paths, values, strict=True)]:
                set_path(config, path, value)
            if config.get("data", {}).get("benchmark") == "real" and any(
                p.startswith("playlists.") for p in [*changes, *paths]
            ):
                raise ValueError("playlists.* settings only apply to the synthetic benchmark")
            grid_label = ", ".join(
                f"{p.rsplit('.', 1)[-1]}={v}" for p, v in zip(paths, values, strict=True)
            )
            label = " ".join(x for x in (name if len(spec.variants) > 1 else "", grid_label) if x)
            yield label or name, Config.model_validate(config)


def run_sweep(
    spec: SweepSpec, progress: Callable[[str], None] | None = None, jobs: int = 1
) -> list[SweepRun]:
    """Evaluate every (variant x grid point) x pipeline, in run order.

    With `jobs` > 1 the points run in parallel worker processes (-1 = one per core). Results
    are identical except latency, which is then measured under load: use jobs=1 for latency.
    """
    points = list(expand(spec))
    for _, config in points:  # fail fast, before any work starts
        unknown = sorted(set(spec.pipelines) - set(config.pipelines))
        if unknown:
            raise ValueError(f"Unknown pipeline(s) {unknown}; have {sorted(config.pipelines)}")
        check_no_leakage(config, spec.split)

    if jobs == 1:
        context = _Context(load_config(spec.base))
        outputs: Iterator[list[SweepRun]] = (context.run(spec, *point) for point in points)
    else:
        from joblib import Parallel, delayed

        parallel = Parallel(n_jobs=jobs, return_as="generator")
        outputs = parallel(delayed(_run_in_worker)(spec, *point) for point in points)

    runs = []
    for point_runs in outputs:
        runs += point_runs
        if progress:
            for run in point_runs:
                metric = f"recall@{max(run.result.ks)}"
                progress(
                    f"{run.variant} / {run.pipeline}: {metric} {run.result.summary[metric]:.4f}"
                )
    return runs


class _Context:
    """Catalogs and playlists cached across the points one process evaluates."""

    def __init__(self, base: Config):
        self.benchmarks = _Benchmarks(base)
        self.catalogs: dict[str, Catalog] = {}

    def run(self, spec: SweepSpec, label: str, config: Config) -> list[SweepRun]:
        key = f"{config.data.tracks_path}|{config.features.model_dump_json()}"
        fit_playlists = None
        if config.features.learned:
            fit_playlists = self.benchmarks.get(config, config.features.fit_split)
            key += f"|{config.data.benchmark}|{config.playlists.model_dump_json()}"
        if key not in self.catalogs:
            self.catalogs[key] = load_catalog(config, fit_playlists)
        playlists = self.benchmarks.get(config, spec.split)[: spec.limit]

        runs = []
        for name in spec.pipelines:
            pipeline_spec = config.pipelines[name]
            result = evaluate_pipeline(
                name,
                build_pipeline(pipeline_spec, self.catalogs[key]),
                playlists,
                config.evaluation.ks,
                spec.split,
                spec={"variant": label, **pipeline_spec.model_dump()},
            )
            runs.append(SweepRun(label, name, result))
        return runs


_WORKER_CONTEXTS: dict[str, _Context] = {}


def _run_in_worker(spec: SweepSpec, label: str, config: Config) -> list[SweepRun]:
    """Worker-process entry point. Worker processes are reused, so their caches carry over."""
    key = str(spec.base)
    if key not in _WORKER_CONTEXTS:
        _WORKER_CONTEXTS[key] = _Context(load_config(spec.base))
    return _WORKER_CONTEXTS[key].run(spec, label, config)


class _Benchmarks:
    """Playlists per (benchmark, split): from disk for real playlists and the base synthetic
    settings, else sampled."""

    def __init__(self, base: Config):
        self.base = base
        self._cache: dict[tuple[str, str], list[EvalPlaylist]] = {}
        self._sampling_catalogs: dict[Path, Catalog] = {}

    def get(self, config: Config, split: str) -> list[EvalPlaylist]:
        path = config.data.playlists_path(split)
        on_disk = config.data.benchmark == "real" or (
            config.playlists == self.base.playlists
            and config.data.tracks_path == self.base.data.tracks_path
        )
        sampled = f"{config.data.tracks_path}|{config.playlists.model_dump_json()}"
        key = (str(path) if on_disk else sampled, split)
        if key not in self._cache:
            if on_disk and not path.exists():
                raise FileNotFoundError(f"{path} not found; {config.data.make_playlists_hint}")
            self._cache[key] = load_playlists(path) if on_disk else self._sample(config, split)
        return self._cache[key]

    def _sample(self, config: Config, split: str) -> list[EvalPlaylist]:
        if split not in config.playlists.splits:
            raise ValueError(f"split {split!r} is not in playlists.splits")
        path = config.data.tracks_path
        if path not in self._sampling_catalogs:
            # The sampler never uses model features, so plain ones will do.
            self._sampling_catalogs[path] = Catalog.load(path, config.features.audio_columns)
        sampler = PlaylistSampler(self._sampling_catalogs[path], config.playlists)
        return sampler.sample(config.playlists.splits[split], split)


def sweep_frame(runs: list[SweepRun]) -> pd.DataFrame:
    """One row per run: summary metrics plus per-strategy ones as `<strategy>:<metric>`."""
    rows = []
    for r in runs:
        row = {"variant": r.variant, "pipeline": r.pipeline, **r.result.summary}
        for strategy, values in r.result.by_strategy.items():
            row |= {f"{strategy}:{metric}": value for metric, value in values.items()}
        rows.append(row)
    return pd.DataFrame(rows)


def sweep_table(runs: list[SweepRun], metrics: list[str]) -> str:
    """Markdown table, one row per (variant, pipeline)."""
    rows = [
        [r.variant, r.pipeline, *(format_metric(r.result.summary.get(m)) for m in metrics)]
        for r in runs
    ]
    return markdown_table(["variant", "pipeline", *metrics], rows, label_columns=2)


def save_sweep(spec: SweepSpec, runs: list[SweepRun], table: str) -> Path:
    out = spec.output_dir / f"{datetime.now():%Y%m%d-%H%M%S}_{spec.name}"
    out.mkdir(parents=True, exist_ok=True)
    sweep_frame(runs).to_csv(out / "results.csv", index=False)
    (out / "results.md").write_text(table + "\n")
    (out / "experiment.yaml").write_text(yaml.safe_dump(spec.model_dump(mode="json")))
    return out


def _deepcopy(config: dict[str, Any]) -> dict[str, Any]:
    return yaml.safe_load(yaml.safe_dump(config))
