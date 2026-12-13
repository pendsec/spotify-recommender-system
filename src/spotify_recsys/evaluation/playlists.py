"""Synthetic playlist benchmark.

The Kaggle dataset has tracks but no playlists or users, so offline evaluation needs a proxy.
We sample playlists from the catalog's genre structure, give the model part of each playlist
(the seeds), and measure how much of the rest (the holdout) it recovers. That is the standard
playlist-continuation protocol (cf. RecSys Challenge 2018).

How a playlist is drawn, per genre component:
1. Pick the genre(s) (see `strategies`).
2. Pick a random anchor track in the genre: the playlist's "mood".
3. Sample tracks without replacement, weighted by
   (1 + popularity)^popularity_bias * exp(-||mood(x) - mood(anchor)||^2 / (2 * bandwidth^2)),
   where mood() is z-scored `mood_features`.

So the signals that predict the holdout are genre, popularity, and sonic similarity to the
rest of the playlist. Real playlists show all three, and no single heuristic captures them
together. That leaves headroom for learned rankers that combine them. With uniform sampling
the benchmark's ceiling is "guess the genre, then pick at random" and nothing else can be
learned.

Caveat: relevance is defined by this generative process, so a model built to mirror it
would win by construction. Read the numbers as a proxy. Comparing methods, and the
per-strategy breakdown, is the useful part. docs/ROADMAP.md covers moving to real playlists.
`mood_features` is fixed config, separate from the model's features, so feature engineering
never changes the benchmark.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from spotify_recsys.catalog import Catalog
from spotify_recsys.config import PlaylistConfig


@dataclass(frozen=True)
class EvalPlaylist:
    playlist_id: str
    strategy: str
    genres: tuple[str, ...]
    seed_ids: tuple[str, ...]
    holdout_ids: tuple[str, ...]


Strategy = Callable[[np.random.Generator, int], tuple[list[str], np.ndarray]]


class PlaylistSampler:
    """Samples reproducible playlists. Each split gets its own RNG stream derived from the seed."""

    def __init__(self, catalog: Catalog, config: PlaylistConfig):
        self.catalog = catalog
        self.config = config
        # Genre labels with exactly the same tracks (singer-songwriter and songwriter) are one
        # genre under two names. Keep the first, so it isn't drawn twice as often or paired with
        # itself in a two-genre playlist.
        self.eligible_genres: list[str] = []
        seen: set[bytes] = set()
        for g in catalog.genre_names:
            members = catalog.genre_members(g)
            if len(np.unique(catalog.song_codes[members])) < config.max_size:
                continue
            signature = np.sort(members).tobytes()
            if signature not in seen:
                seen.add(signature)
                self.eligible_genres.append(str(g))
        self.strategies: dict[str, Strategy] = {
            "single_genre": self._single_genre,
            "multi_genre": self._multi_genre,
        }
        unknown = sorted(set(config.strategies) - set(self.strategies))
        if unknown:
            raise ValueError(f"Unknown strategies {unknown}; have {sorted(self.strategies)}")
        if len(self.eligible_genres) < 2:
            raise ValueError(f"Need >= 2 genres with >= {config.max_size} distinct songs")

        self._popularity_weight = (1.0 + catalog.popularity) ** config.popularity_bias
        mood = catalog.tracks[config.mood_features].to_numpy(dtype=np.float64)
        self._mood = (mood - mood.mean(axis=0)) / np.maximum(mood.std(axis=0), 1e-12)

    def sample(self, n: int, split: str) -> list[EvalPlaylist]:
        rng = np.random.default_rng([self.config.seed, zlib.crc32(split.encode())])
        names = list(self.config.strategies)
        weights = np.array([self.config.strategies[s] for s in names], dtype=np.float64)
        weights /= weights.sum()

        playlists = []
        for i in range(n):
            strategy = names[rng.choice(len(names), p=weights)]
            size = int(rng.integers(self.config.min_size, self.config.max_size + 1))
            genres, members = self.strategies[strategy](rng, size)
            playlists.append(self._split(f"{split}-{i:05d}", strategy, genres, members, rng))
        return playlists

    def _single_genre(self, rng: np.random.Generator, size: int) -> tuple[list[str], np.ndarray]:
        genres = [str(rng.choice(self.eligible_genres))]
        return genres, self._draw(rng, genres, size)

    def _multi_genre(self, rng: np.random.Generator, size: int) -> tuple[list[str], np.ndarray]:
        """Two random genres, split evenly: a deliberately bimodal playlist."""
        genres = [str(g) for g in rng.choice(self.eligible_genres, size=2, replace=False)]
        return genres, self._draw(rng, genres, size)

    def _draw(self, rng: np.random.Generator, genres: Sequence[str], size: int) -> np.ndarray:
        """`size` tracks spread evenly over `genres`, with no song appearing twice."""
        quotas = np.full(len(genres), size // len(genres))
        quotas[: size % len(genres)] += 1
        chosen: list[int] = []
        seen_songs: set[int] = set()
        for genre, quota in zip(genres, quotas, strict=True):
            members = self.catalog.genre_members(genre)
            weights = self._sampling_weights(rng, members)
            # Weighted sampling without replacement (Efraimidis-Spirakis): sort Exp(1) / w.
            order = members[np.argsort(rng.exponential(size=len(members)) / weights)]
            taken = 0
            for idx in order:
                song = int(self.catalog.song_codes[idx])
                if song in seen_songs:
                    continue
                seen_songs.add(song)
                chosen.append(int(idx))
                taken += 1
                if taken == quota:
                    break
        return np.asarray(chosen)

    def _sampling_weights(self, rng: np.random.Generator, members: np.ndarray) -> np.ndarray:
        weights = self._popularity_weight[members]
        if self.config.mood_bandwidth is not None:
            anchor = self._mood[rng.choice(members)]
            sq_dist = ((self._mood[members] - anchor) ** 2).sum(axis=1)
            weights = weights * np.exp(-sq_dist / (2.0 * self.config.mood_bandwidth**2))
        return weights + 1e-12  # keep every track reachable; avoids division by zero

    def _split(
        self,
        playlist_id: str,
        strategy: str,
        genres: list[str],
        members: np.ndarray,
        rng: np.random.Generator,
    ) -> EvalPlaylist:
        ids = self.catalog.track_ids[rng.permutation(members)]
        n_seeds = min(max(1, round(len(ids) * self.config.seed_fraction)), len(ids) - 1)
        return EvalPlaylist(
            playlist_id=playlist_id,
            strategy=strategy,
            genres=tuple(genres),
            seed_ids=tuple(str(t) for t in ids[:n_seeds]),
            holdout_ids=tuple(str(t) for t in ids[n_seeds:]),
        )


def save_playlists(playlists: Sequence[EvalPlaylist], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "playlist_id": p.playlist_id,
            "strategy": p.strategy,
            "genres": list(p.genres),
            "seed_ids": list(p.seed_ids),
            "holdout_ids": list(p.holdout_ids),
        }
        for p in playlists
    ]
    pd.DataFrame(rows).to_parquet(path, index=False)


def load_playlists(path: Path) -> list[EvalPlaylist]:
    df = pd.read_parquet(path)
    return [
        EvalPlaylist(
            playlist_id=r.playlist_id,
            strategy=r.strategy,
            genres=tuple(r.genres),
            seed_ids=tuple(r.seed_ids),
            holdout_ids=tuple(r.holdout_ids),
        )
        for r in df.itertuples(index=False)
    ]
