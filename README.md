# Spotify Playlist Recommender

Given the tracks already in a playlist, recommend tracks to add. The data is the
[Kaggle Spotify Tracks dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset)
(about 90k tracks, 114 genres, Spotify audio features). The design is a two-stage recommender
(candidate generation, then ranking) with an offline evaluation harness. It is built in phases,
from simple baselines up to learned rankers, learned embeddings, and an LLM agent that steers
recommendations from natural language.

**Status:** Phases 0 and 1 are done: the [exploratory analysis](notebooks/01_eda.ipynb),
feature engineering with a learned metric, a genre-constrained content heuristic that beats the
best baseline by 53% on recall@100 (test), and a check of how that result depends on the
benchmark's assumptions.
Next steps are in [docs/ROADMAP.md](docs/ROADMAP.md).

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
        g4[genre content<br/>Phase 1]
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
make notebooks  # re-execute every notebook, including the end-to-end pipeline walkthrough
make test    # unit + end-to-end tests (no dataset needed)
make lint
```

The `recsys` CLI (`.venv/bin/recsys --help`):

```bash
recsys search "daft punk"
recsys recommend 2Foc5Q5nqNiosCNqttzHof 2cGxRwrMyEAp8dEbuZaVv6 -k 10   # genre_content by default
recsys evaluate -p genre_popularity -p genre_content --split val
recsys sweep configs/experiments/feature_ablation.yaml                  # compare config variants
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
| 157 tracks with `tempo == 0`, mostly white-noise sleep tracks with no detectable beat | Reported by `recsys preprocess`; imputed with the genre's median tempo for modeling (`features.impute_tempo`) |
| Genre labels come from Spotify's genre search and overlap: `singer-songwriter` and `songwriter` are the same 1,000 tracks | Negligible for the benchmark (no val two-genre playlist uses an overlapping pair). Merging them would re-draw every playlist and break comparisons with earlier results, so it waits until the benchmark changes anyway |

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

Hits are matched at the song level: recommending any release of a held-out song counts, and
recommendation lists never contain two releases of one song.

Splits: `train` (5k playlists) for fitting learned models, `val` (1k) for development and
tuning, and `test` (1k) only for milestone numbers. Every reported number averages over all the
playlists in a split. Each run writes `summary.json` and a per-playlist CSV (with each
playlist's seed and held-out counts) to `artifacts/eval/`.

**How precise are 1,000 playlists?** Per-playlist recall varies a lot (standard deviation about
0.17), but the average is tight. On val, `genre_content`'s recall@100 is 0.253 with a bootstrap
95% interval of [0.243, 0.263]. Its lead over `genre_popularity`, resampled as paired
per-playlist differences, is 0.081 [0.073, 0.090]. So 1,000 playlists comfortably separate the
methods compared here, but differences under about 0.01 are noise
(`evaluation.metrics.bootstrap_ci`).

## Results

### Phase 1 milestone (test)

All tuning happened on `val`; `test` (1,000 playlists) was run once at the end
(`recsys sweep configs/experiments/phase1_summary.yaml --split test`). Latency is
single-threaded brute force on a laptop.

| pipeline | features | recall@10 | recall@100 | ndcg@10 | r_precision | coverage@100 | diversity@10 | popularity@10 | p95 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| popularity | n/a | 0.0008 | 0.0066 | 0.0013 | 0.0014 | 0.0012 | 0.648 | 97.2 | 1.1 |
| genre_popularity | n/a | 0.0219 | 0.1676 | 0.0403 | 0.0364 | 0.1187 | 0.629 | 71.3 | 1.3 |
| content_knn | v0 | 0.0020 | 0.0169 | 0.0035 | 0.0034 | 0.2387 | 0.133 | 36.8 | 1.8 |
| hybrid (content_knn + genre_popularity, RRF) | v0 | 0.0154 | 0.1109 | 0.0313 | 0.0246 | 0.2146 | 0.480 | 55.8 | 3.2 |
| genre_content | v0 | 0.0354 | 0.2277 | 0.0659 | 0.0574 | 0.2437 | 0.302 | 64.7 | 4.2 |
| **genre_content** | **engineered** | **0.0400** | **0.2558** | **0.0743** | **0.0634** | 0.2862 | 0.387 | 63.6 | 4.3 |

`genre_content` scores tracks in the seed genres by genre affinity, popularity, and a kernel
density over the seeds in a learned feature space (`candidates/genre_content.py`). It beats
`genre_popularity` by 53% on recall@100 and 84% on NDCG@10, while recommending less popular
tracks and covering more of the catalog. The val numbers agree (recall@100 0.253 vs. 0.171), so
tuning on val did not overfit.

### What moved the needle (val)

Each row adds one change to the row above. The three "with ..." rows are alternatives on top of
the feature fixes. Sweeps are in `configs/experiments/`.

| step | recall@100 | ndcg@10 |
|---|---:|---:|
| `genre_popularity` (the v0 bar) | 0.1714 | 0.0375 |
| `genre_content` with v0 features, default settings | 0.2130 | 0.0576 |
| tuned kernel width (0.5 × median seed distance) | 0.2283 | 0.0634 |
| EDA feature fixes: impute `tempo == 0`, rank-transform long tails, instrumental flag | 0.2192 | 0.0606 |
| ... with catalog whitening | 0.2126 | 0.0585 |
| ... with a metric learned by RCA (within-playlist whitening) | 0.2248 | 0.0612 |
| ... **with per-feature weights learned by KISSME (playlist vs. genre)** | **0.2526** | **0.0662** |

- **Searching for sound only inside the seed genres is the biggest win.** The EDA showed audio
  features can't find the genre (13.5% of audio neighbors share one) but can order tracks
  within it. That alone beats `genre_popularity` by 33% once the kernel width is tuned.
- **The hand-built EDA fixes were neutral.** Imputing tempo touches 157 tracks. The rank
  transforms and the flag spread out features that don't predict playlist membership, which
  adds noise under plain Euclidean distance. They are kept because they are correct data
  handling and may matter on real playlists, and the learned metric gives them zero weight
  here anyway.
- **A learned metric helps only with the right negatives.** Unsupervised whitening hurts. RCA
  treats any feature that is consistent within playlists as relevant, but most features are
  already consistent within a genre. KISSME (Köstinger et al., 2012) contrasts same-playlist
  pairs with same-genre pairs, the hard negatives a genre-constrained retriever faces. That is
  +11% recall@100 (+12% on test). The per-feature version beats the full-matrix one (0.2454),
  and the feature fixes make no difference under it (0.2526–0.2528).
- **The learned weights are interpretable:** valence 1.00, energy 0.90, danceability 0.87,
  acousticness 0.84, loudness 0.39, liveness 0.23, tempo 0.22, and 0 for speechiness,
  instrumentalness, and the flag. **Caveat:** the top four are exactly the benchmark's mood
  features. The metric recovered the sampling recipe from training playlists alone, which shows
  the method finds the signal, not that it would lift real-world results by 11%. In the same
  way, the best popularity exponent sits around 1.0, the benchmark's `popularity_bias` (the
  optimum is flat from 0.75 to 1.25).
- **Kernel density vs. centroid** fixes two-genre playlists: recall@100 rises from 0.138 to
  0.158 (+15%), while single-genre playlists dip from 0.356 to 0.352. It costs latency (p95 1.4
  to 4.4 ms) and some diversity (0.42 to 0.38).
- **Global content kNN can't be rescued** by features or aggregation (recall@100 0.010–0.018
  across every variant):
  its problem is genre, not the metric. KISSME makes it slightly worse, because it is learned
  for genre-constrained retrieval.
- **Accuracy vs. diversity:** narrower kernels are more accurate but less diverse.
  diversity@10 goes from 0.38 at the chosen width to 0.46 at twice the width, for 5% less
  recall@100.

### Sensitivity: how much do these results depend on the benchmark? (val)

The benchmark builds playlists from genre, popularity, and mood, so the results above depend on
how strong each signal is. `configs/experiments/sensitivity.yaml` re-samples the train and val
playlists under other settings and re-runs the methods, with pipeline settings fixed at their
tuned values and the learned metric re-fit on each variant. Recall@100 of `genre_content`
(engineered) relative to `genre_popularity`:

| popularity_bias \ mood_bandwidth | 0.5 (tight moods) | 1.0 (default) | 2.0 (loose) | none |
|---|---:|---:|---:|---:|
| 0 (popularity plays no part) | +238% | +72% | +3% | 0% |
| 0.5 | +214% | +62% | 0% | 0% |
| 1.0 (default) | +189% | **+47%** | −5% | 0% |
| 2.0 | +140% | +37% | −9% | −12% |

- **Where playlists are coherent in mood (bandwidth ≤ 1), every conclusion holds** at every
  popularity setting: `genre_content` > `genre_popularity` > global `content_knn` (last
  everywhere), and the learned metric beats v0 features by 9–36%.
- **Where mood coherence is weak or absent, the advantage disappears**, and with a strong
  popularity bias `genre_content` loses by up to 12%. The balance between its sound and
  popularity terms was tuned on the default benchmark and does not transfer. This is the main
  argument for learning the combination instead (Phase 3).
- **The learned metric mostly fails safe.** With no mood signal, KISSME gives every feature zero
  weight in 3 of 4 settings, and `genre_content` then matches `genre_popularity` exactly. With
  v0 features the sound term is pure noise there and costs 6–15%.
- **One weakness:** at `popularity_bias` 2 with no mood signal, KISSME learned a small spurious
  weight on liveness. The kernel width is relative to the seeds' spread, which erases the
  metric's overall scale, so that near-zero metric still got full influence. KISSME distances
  sit on a log-likelihood scale, so an absolute kernel width would let a weak metric have a weak
  effect (on the roadmap).

### Playlist size: more context, more targets (val)

Benchmark playlists have 20 to 50 tracks, half of them seeds. Within that range, bigger playlists
give more hits but not a higher recall, because seeds and held-out tracks grow together.
`configs/experiments/playlist_size.yaml` separates the two effects by re-sampling playlists at
fixed sizes. Each variant is a fresh sample of 1,000 playlists, so differences under about
0.01 recall are noise.

| design | seeds + held out | `genre_popularity` recall@100 | `genre_content` recall@100 | hits in top 100 | hit rate@10 | ndcg@10 |
|---|---|---:|---:|---:|---:|---:|
| bigger held-out half | 10 + 5 | 0.165 | 0.238 | 1.2 | 15% | 0.030 |
| | 10 + 20 | 0.168 | 0.243 | 4.9 | 46% | 0.074 |
| | 10 + 80 | 0.163 | 0.239 | 19.1 | 87% | 0.275 |
| more seeds | 5 + 20 | 0.158 | 0.236 | 4.7 | 47% | 0.076 |
| | 20 + 20 | 0.171 | 0.263 | 5.3 | 50% | 0.084 |
| | 40 + 20 | 0.178 | 0.278 | 5.6 | 55% | 0.095 |
| | 80 + 20 | 0.182 | 0.274 | 5.5 | 53% | 0.096 |
| both | 5 + 5 | 0.172 | 0.235 | 1.2 | 16% | 0.027 |
| | 50 + 50 | 0.168 | 0.259 | 12.9 | 77% | 0.198 |

The last three columns are for `genre_content`.

- **A bigger held-out half gives more hits, not a better score.** From 5 to 80 held-out tracks,
  hits in the top 100 grow 16× while recall@100 stays at 0.24. Each held-out track has about the
  same chance of being found, however many there are.
- **So only recall@K is comparable across playlist sizes.** Hit rate@10 and NDCG@10 grow with
  the held-out half (NDCG@10 rises from 0.030 to 0.275), so compare them only at the same size
  distribution. This is why recall@K is the headline metric.
- **More seeds help, up to about 40.** With 20 held out, recall@100 rises 18% from 5 to 40
  seeds, then flattens: more seeds give a better estimate of the playlist's mood and genres.
- **The ranking holds at every size.** `genre_content` leads `genre_popularity` by 37–56%. The
  lead is smallest with 5 seeds + 5 held out, where a two-genre playlist has only 2–3 seeds per
  genre to estimate its density from.

### v0 baselines (val)

The Phase 0 baselines with v0 features, for reference. Phase 0 matched hits by track ID
(`genre_popularity` scored 0.157 that way, the figure quoted in the EDA notebook). These numbers
are re-measured with song-level matching.

| pipeline | recall@10 | recall@100 | ndcg@10 | r_precision | coverage@100 | diversity@10 | popularity@10 | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| popularity | 0.0010 | 0.0058 | 0.0015 | 0.0016 | 0.0011 | 0.648 | 97.2 | 1.1 |
| genre_popularity | **0.0217** | **0.1714** | **0.0375** | **0.0363** | 0.1165 | 0.630 | 72.3 | 1.1 |
| content_knn | 0.0015 | 0.0142 | 0.0028 | 0.0026 | 0.2364 | 0.133 | 37.0 | 1.8 |
| hybrid (content_knn + genre_popularity, RRF) | 0.0148 | 0.1093 | 0.0278 | 0.0229 | 0.2112 | 0.483 | 56.8 | 3.0 |

What the baselines show:

- **`genre_popularity` is the bar to beat.**
- **Audio features alone don't identify genre.** Content kNN over the full catalog finds
  tracks that *sound* alike but come from unrelated genres. Daft Punk seeds return Rammstein,
  for example. Its centroid also falls apart on two-genre playlists: recall@100 is 0.005 there,
  against 0.024 on single-genre playlists.
- **Naive fusion hurts.** Unweighted RRF with a weak retriever scores below the strong
  retriever on its own (0.109 vs. 0.171). Combining signals well needs learned weights, which
  is the motivation for learning-to-rank in Phase 3.
- **The beyond-accuracy metrics show what each method gives up.** Popularity gives everyone the
  same 100 hits (0.1% coverage). Content kNN covers the most of the catalog, but its lists are
  the least diverse.

## Project layout

```
configs/default.yaml   data paths, features, benchmark settings, named pipelines
configs/experiments/   sweeps: feature ablation, tuning, Phase 1 summary, sensitivity,
                       playlist size
src/spotify_recsys/
  data/                download.py (kagglehub), preprocess.py (raw CSV -> tracks.parquet)
  catalog.py           tracks + feature matrix + genre matrix, addressed by integer index
  features.py          feature engineering: imputation, transforms, flags, learned metrics
  candidates/          retrieval stage: popularity, genre popularity, content kNN (centroid
                       or KDE), genre_content (the Phase 1 heuristic)
  ranking/             scoring stage: Ranker, reciprocal rank fusion
  pipeline.py          generators -> ranker -> top-K; builds pipelines and catalogs from config
  evaluation/          playlists.py (benchmark), metrics.py, evaluate.py (runner, tables)
  experiments.py       config sweeps (`recsys sweep`)
  cli.py               the `recsys` command
tests/                 unit + end-to-end tests on a synthetic catalog
notebooks/             01_eda.ipynb (exploratory analysis), 02_pipeline.ipynb (runs the five
                       stages end to end: download, preprocess, benchmark, features, use)
docs/ROADMAP.md        phased plan
```

**Adding a model:** subclass `CandidateGenerator` (implement `score_all`, or override
`generate` for an ANN index) or `Ranker` (implement `score`). Register it in `pipeline.py`,
add a named pipeline to `configs/default.yaml`, and run `recsys evaluate`. To compare
settings, write an experiment file in `configs/experiments/` and run `recsys sweep`.
