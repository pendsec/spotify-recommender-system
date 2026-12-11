# Spotify Playlist Recommender

Given the tracks already in a playlist, recommend tracks to add. The data is the
[Kaggle Spotify Tracks dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset)
(about 90k tracks, 114 genres, Spotify audio features). The design is a two-stage recommender
(candidate generation, then ranking) with an offline evaluation harness. It is built in phases,
from simple baselines up to learned rankers, learned embeddings, and an LLM agent that steers
recommendations from natural language.

**Status:** Phase 0 (foundations) is done: data pipeline, benchmark, metrics, four baselines,
CLI, tests, and CI. Phase 1 has started with the
[exploratory analysis](notebooks/01_eda.ipynb). Next steps are in
[docs/ROADMAP.md](docs/ROADMAP.md).

## Architecture

```mermaid
flowchart LR
    raw[Kaggle CSV<br/>114k rows] --> prep[preprocess<br/>dedupe, genre lists, song_key]
    prep --> cat[(Catalog<br/>89.7k tracks)]
    seeds[Playlist seed tracks] --> cg
    cat --> cg
    subgraph cg [Candidate generation]
        direction TB
        g1[popularity]
        g2[genre popularity]
        g3[content kNN]
    end
    cg -->|~500 per generator| rank[Ranking<br/>RRF, later LTR]
    rank --> out[Top-K recommendations]
    agent[LLM agent<br/>Phase 5] -.->|tools| cg
    agent -.->|tools| rank
    bench[Synthetic playlists<br/>train / val / test] --> evalh[Offline evaluation]
    out --> evalh
```

- **Candidate generators** are cheap, high-recall retrievers that run independently and each
  return a few hundred tracks.
- **The ranker** gives each pooled candidate a final score. This is where per-candidate
  features and learned models go.
- Both stages use the same interfaces, so the LLM agent (Phase 5) can call them as tools.

## Quickstart

```bash
make setup   # .venv + editable install with dev and notebook extras
make data    # download from Kaggle -> clean -> sample the benchmark playlists
make eval    # evaluate every pipeline in configs/default.yaml on the val split
make eda     # re-execute the EDA notebook (about a minute)
make test    # unit + end-to-end tests (no dataset needed)
make lint
```

The `recsys` CLI (`.venv/bin/recsys --help`):

```bash
recsys search "daft punk"
recsys recommend 2Foc5Q5nqNiosCNqttzHof 2cGxRwrMyEAp8dEbuZaVv6 -k 10 --pipeline hybrid
recsys evaluate -p genre_popularity -p hybrid --split val
```

The download goes through `kagglehub` and worked without Kaggle credentials when this was
written. If Kaggle asks you to authenticate, create an API token under Kaggle → Settings → API
and save it as `~/.kaggle/kaggle.json`.

## Data

| Raw-file quirk | Handling |
|---|---|
| 114,000 rows but 89,740 tracks: one row per (track, genre), and 16,299 tracks appear under more than one genre | Collapse to one row per track with a `genres` list |
| Only 81,206 distinct songs: the same recording appears under several `track_id`s (single, album, compilation) | `song_key` (normalized name + artists). Re-releases of a seed are never recommended, and benchmark playlists never contain a song twice |
| Popularity differs across a track's duplicate rows (720 tracks) | Keep the max |
| 1 row with no name, artist, or album | Dropped |
| 157 tracks with `tempo == 0`, mostly white-noise sleep tracks with no detectable beat | Reported by `recsys preprocess`; to be treated as missing (Phase 1) |
| Genre labels come from Spotify's genre search and overlap: `singer-songwriter` and `songwriter` are the same 1,000 tracks | Negligible for the benchmark (no val two-genre playlist uses an overlapping pair); merging identical genres is on the roadmap |

### Exploratory analysis

[`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb) covers the catalog end to end, and each
section ends with what it means for the model. The headlines:

- **Sound doesn't find genre.** Only 13.5% of a track's 10 nearest audio neighbors share a
  genre with it, against 1.3% for random pairs and 88% for two songs by the same artist. That
  is why the content kNN baseline is weak. Separability ranges from 78% (comedy) to 3%
  (spanish): genres defined by language or region are invisible to audio features.
- **Popularity 0 mostly marks duplicate copies.** Plays go to a song's canonical release:
  41% of tracks from re-released songs are at 0, against 5% of the rest.
- **Popularity is a separate signal.** It barely correlates with any audio feature
  (|ρ| ≤ 0.12). Across the catalog popular tracks are more danceable and louder, but within a
  genre the trend almost disappears. It comes from the genre mix.
- **Three features measure one thing.** Energy, loudness, and acousticness are strongly
  correlated (|ρ| 0.54–0.75), so Euclidean distance counts "intensity" three times.
- **The benchmark sampler works as designed.** Val playlists are more coherent in mood
  (spread 0.63 vs. 0.78) and more popular (mean 45 vs. 33) than random draws from the same
  genres.

## Evaluation

The dataset has no playlists or users, so the benchmark is synthetic. It follows the standard
playlist-continuation protocol: each playlist has 20 to 50 tracks, half are given to the model
as seeds, and the score is how much of the held-out half the top-K recovers.

**How playlists are sampled** (`evaluation/playlists.py`): choose one genre (`single_genre`) or
two random genres (`multi_genre`, which tests playlists with two distinct styles). Pick a random
anchor track per genre as the playlist's "mood". Then sample tracks without replacement,
weighted by `(1 + popularity)^popularity_bias × exp(-mood_distance² / 2·bandwidth²)`.

**Why not uniform sampling?** With uniform sampling inside a genre, the best possible model is
"guess the genre, then pick at random". That leaves nothing for a learned model to learn. The
first version of this benchmark worked that way, and `genre_popularity` hit exactly that
ceiling. The current sampler builds in three signals that real playlists also have: genre,
popularity skew, and a consistent sound. No single heuristic captures all three.

**Caveat:** relevance comes from this sampling process, so treat absolute numbers as a proxy.
Comparing methods and the per-strategy breakdowns is what matters. Real playlist data is on
the roadmap.

| Metrics | |
|---|---|
| Accuracy | Recall@K, Precision@K, NDCG@K, HitRate@K, R-precision, MRR |
| Beyond accuracy | catalog coverage, intra-list diversity, mean popularity of recommendations |
| Systems | p95 latency per request |

Splits: `train` (5k playlists) for fitting learned models, `val` (1k) for development and
tuning, and `test` (1k) only for milestone numbers. Each run writes `summary.json` and a
per-playlist CSV to `artifacts/eval/`.

## Results

v0 baselines on `val` (1,000 playlists). Latency is single-threaded brute force on a laptop.

| pipeline | recall@10 | recall@100 | ndcg@10 | r_precision | coverage@100 | diversity@10 | popularity@10 | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| popularity | 0.0009 | 0.0050 | 0.0014 | 0.0014 | 0.0011 | 0.648 | 97.2 | 1.2 |
| genre_popularity | **0.0184** | **0.1573** | **0.0312** | **0.0319** | 0.1169 | 0.628 | 72.4 | 1.2 |
| content_knn | 0.0014 | 0.0131 | 0.0026 | 0.0024 | 0.2425 | 0.127 | 35.8 | 2.6 |
| hybrid (content_knn + genre_popularity, RRF) | 0.0123 | 0.0962 | 0.0234 | 0.0194 | 0.2165 | 0.475 | 55.9 | 3.6 |

What the baselines show:

- **`genre_popularity` is the bar to beat.**
- **Audio features alone don't identify genre.** Content kNN over the full catalog finds
  tracks that *sound* alike but come from unrelated genres. Daft Punk seeds return Rammstein,
  for example. Its centroid also falls apart on two-genre playlists: recall@100 is 0.005 there,
  against 0.022 on single-genre playlists.
- **Naive fusion hurts.** Unweighted RRF with a weak retriever scores below the strong
  retriever on its own (0.096 vs. 0.157). Combining signals well needs learned weights, which
  is the motivation for learning-to-rank in Phase 3.
- **The beyond-accuracy metrics show what each method gives up.** Popularity gives everyone the
  same 100 hits (0.1% coverage). Content kNN covers the most of the catalog, but its lists are
  the least diverse.

## Project layout

```
configs/default.yaml   data paths, features, benchmark settings, named pipelines
src/spotify_recsys/
  data/                download.py (kagglehub), preprocess.py (raw CSV -> tracks.parquet)
  catalog.py           tracks + feature matrix + genre matrix, addressed by integer index
  features.py          audio feature encoding (feature engineering goes here)
  candidates/          retrieval stage: CandidateGenerator, popularity, genre, content kNN
  ranking/             scoring stage: Ranker, reciprocal rank fusion
  pipeline.py          generators -> ranker -> top-K; builds pipelines from config
  evaluation/          playlists.py (benchmark), metrics.py, evaluate.py (runner, tables)
  cli.py               the `recsys` command
tests/                 unit + end-to-end tests on a synthetic catalog
notebooks/             01_eda.ipynb (exploratory analysis); later analysis notebooks
docs/ROADMAP.md        phased plan
```

**Adding a model:** subclass `CandidateGenerator` (implement `score_all`, or override
`generate` for an ANN index) or `Ranker` (implement `score`). Register it in `pipeline.py`,
add a named pipeline to `configs/default.yaml`, and run `recsys evaluate`.
