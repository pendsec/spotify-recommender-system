# Spotify Playlist Recommender

Given the tracks already in a playlist, recommend tracks to add. The catalog is the
[Kaggle Spotify Tracks dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset)
(about 90k tracks, 114 genres, Spotify audio features). Evaluation uses real user playlists
from the [Spotify Playlists dataset](https://zenodo.org/records/2594557) (Pichl et al., 2015),
matched to the catalog by name. The design is a two-stage recommender
(candidate generation, then ranking) with an offline evaluation harness. It is built in phases,
from simple baselines up to learned rankers, learned embeddings, and an LLM agent that steers
recommendations from natural language.

**Status:** Phases 0 and 1 are done, and Phase 2 is done apart from a larger catalog. Other
songs by the seeds' artists are the strongest baseline (recall@100 0.265, +80% over genre
popularity; see [Results](#results)), and the
[playlist analysis](notebooks/03_playlists.ipynb) shows that co-occurrence in other playlists
is stronger still. Next steps are in [docs/ROADMAP.md](docs/ROADMAP.md).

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
        g5[same artist<br/>Phase 2]
    end
    cg -->|~500 per generator| rank[Ranking<br/>RRF, later LTR]
    rank --> out[Top-K recommendations]
    agent[LLM agent<br/>Phase 5] -.->|tools| cg
    agent -.->|tools| rank
    cat --> bench[Benchmark playlists<br/>train / val / test]
    real[Spotify Playlists dataset<br/>matched by name] --> bench
    bench --> evalh[Offline evaluation]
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
make data    # download the catalog (Kaggle) and playlists (Zenodo) -> clean -> build the benchmark
make eval    # evaluate every pipeline in configs/default.yaml on the val split
make eda     # re-execute the two EDA notebooks (catalog, playlists)
make notebooks  # re-execute every notebook, including the end-to-end pipeline walkthrough
make test    # unit + end-to-end tests (no dataset needed)
make lint
```

The `recsys` CLI (`.venv/bin/recsys --help`):

```bash
recsys search "daft punk"
recsys recommend 2Foc5Q5nqNiosCNqttzHof 2cGxRwrMyEAp8dEbuZaVv6 -k 10   # genre_content by default
recsys evaluate -p genre_popularity -p same_artist --split val        # compare pipelines
recsys sweep configs/experiments/baselines.yaml --jobs 4               # compare config variants
recsys candidates -p genre_content -p same_artist                      # candidate-pool recall
recsys index-bench                                                     # exact vs. HNSW search
```

The catalog download goes through `kagglehub` and worked without Kaggle credentials when this
was written. The playlists come from Zenodo (`recsys download-playlists`, 189 MB, checksum
verified); `recsys make-playlists` matches them to the catalog in under a minute. If Kaggle asks you to authenticate, create an API token under Kaggle → Settings → API
and save it as `~/.kaggle/kaggle.json`.

## Data

| Raw-file quirk | Handling |
|---|---|
| 114,000 rows but 89,740 tracks: one row per (track, genre), and 16,299 tracks appear under more than one genre | Collapse to one row per track with a `genres` list |
| Only 80,953 distinct songs: the same recording appears under several `track_id`s (single, album, compilation, remaster) | `song_key`: normalized name + artists, with re-issue suffixes such as "- Remastered 2011" or "- Radio Edit" stripped. Re-releases of a seed are never recommended, and benchmark playlists never contain a song twice |
| Popularity differs across a track's duplicate rows (720 tracks) | Keep the max |
| 1 row with no name, artist, or album | Dropped |
| 157 tracks with `tempo == 0`, mostly white-noise sleep tracks with no detectable beat | Reported by `recsys preprocess`; imputed with the genre's median tempo for modeling (`features.impute_tempo`) |
| Genre labels come from Spotify's genre search and overlap: `singer-songwriter` and `songwriter` are the same 1,000 tracks | Kept as is for now. Genre affinity counts such a pair twice, so merging identical labels is a cheap fix (`01_eda.ipynb`) |

### Playlists

The [Spotify Playlists dataset](https://zenodo.org/records/2594557) by M. Pichl, E. Zangerle,
and G. Specht ("Towards a Context-Aware Music Recommendation Approach: What is Hidden in the
Playlist Name?", ICDM Workshops 2015; CC BY 4.0) has 12.9M rows of (user, artist, track,
playlist name) from 15.9k Spotify users, crawled in 2015. It has names, not Spotify IDs, so
`data/playlists.py` matches songs to the catalog: normalized track name (re-issue suffixes
stripped, as in `song_key`) plus first credited artist. Where several releases match, the most
popular one stands in for the song.

| Step | Playlists |
|---|---:|
| (user, playlist name) pairs in the dataset | 231,575 |
| with at least one catalog song (9% of entries match; 23% of catalog songs appear) | 116,181 |
| minus auto-generated lists: "Starred", "Liked from Radio", Shazam lists, in every language found | 108,705 |
| minus album copies (Spotify names them "Artist – Album", with an en dash) | 96,062 |
| minus fewer than 20 or more than 100 catalog songs | 9,873 |
| minus libraries: more than 500 tracks in all | 8,739 |
| minus copies: Jaccard overlap ≥ 0.8 with an earlier playlist, mostly one public playlist saved by several users | **8,329** |

Users are split 70/15/15 by a hash of their ID, so no user's playlists span two splits: 5,861
train, 1,221 val, and 1,247 test playlists, with a median of 30 catalog songs. About 11k of
the 12.9M lines have unescaped quotes and can't be parsed; they are skipped.

### Exploratory analysis

[`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb) covers the catalog end to end, and each
section ends with what it means for the model. The headlines:

- **Sound doesn't find genre.** Only 13.5% of a track's 10 nearest audio neighbors share a
  genre with it, against 1.3% for random pairs and 88% for two songs by the same artist. That
  is why the content kNN baseline is weak. Separability ranges from 78% (comedy) to 3%
  (spanish): genres defined by language or region are invisible to audio features.
- **Popularity 0 mostly marks duplicate copies.** Plays go to a song's canonical release:
  40% of tracks from re-released songs are at 0, against 5% of the rest.
- **Popularity is a separate signal.** It barely correlates with any audio feature
  (|ρ| ≤ 0.12). Across the catalog popular tracks are more danceable and louder, but within a
  genre the trend almost disappears. It comes from the genre mix.
- **Three features measure one thing.** Energy, loudness, and acousticness are strongly
  correlated (|ρ| 0.54–0.75), so Euclidean distance counts "intensity" three times.

[`notebooks/03_playlists.ipynb`](notebooks/03_playlists.ipynb) does the same for the
playlists:

- **Playlists are not built around a genre.** The most common genre covers a median of 30% of
  a playlist's songs, against 58% for random songs drawn from its two most common genres.
- **They are much more popular than their genres** (mean popularity 63, against 36 for random
  songs from the same genres) and barely more coherent in mood (spread 0.71 vs. 0.75).
- **They agree on intensity and vocals, not mood.** KISSME fit on the train playlists weights
  loudness, the instrumental flag, and acousticness, and gives valence and danceability zero
  weight.
- **Names predict sound.** Sleep and study playlists are calm, study ones instrumental; party
  and workout playlists are energetic; metal is the least acoustic. That is ground truth for
  the Phase 5 agent's natural-language steering.
- **Co-occurrence is the strongest signal.** Counting how often songs share a train playlist
  with the seeds puts 43% of held-out songs in the top 100, against 0.27 recall@100 for the
  best baseline (`same_artist`).
- **Coverage is skewed to the 2015 audience:** rock genres are well represented (grunge 79% of
  its songs), regional and mood genres barely (mandopop, malay, iranian, study, sad: 2% or
  less). Results speak for the catalog's rock and pop core.

## Evaluation

The benchmark follows the standard playlist-continuation protocol: half of each playlist is
given to the model as seeds, and the score is how much of the held-out half the top-K
recovers. The playlists are user playlists from the Spotify Playlists dataset, matched to the
catalog and filtered as described under [Data](#playlists): 8,329 playlists with 20 to 100
catalog songs, split by user. Relevance comes from real people, which is the point. Caveats:
- The playlists are from 2015 and the catalog snapshot from about 2022, and only 23% of
  catalog songs appear in any playlist. Results speak for the catalog's rock and pop core;
  regional and mood genres barely appear.
- A benchmark playlist is the part of a real playlist that is in the catalog (a median 23% of
  it), so seeds and held-out songs are both samples of the real playlist.
- `popularity` is the 2022 value, not the popularity when the playlist was made.

| Metrics | |
|---|---|
| Accuracy | Recall@K, Precision@K, NDCG@K, HitRate@K, R-precision, MRR |
| Beyond accuracy | catalog coverage, intra-list diversity, mean popularity of recommendations |
| Systems | p95 latency per request |

Hits are matched at the song level: recommending any release of a held-out song counts, and
recommendation lists never contain two releases of one song.

Splits: `train` (5,861 playlists) for fitting learned models, `val` (1,221) for development
and tuning, and `test` (1,247) only for milestone numbers. Every reported number averages over
all the playlists in a split. Each run writes `summary.json` and a per-playlist CSV (with each
playlist's segment and its seed and held-out counts) to `artifacts/eval/`. Results are also
broken down by segment: `one_artist` (one artist on at least half the songs, about 6%),
`one_genre` (one genre on at least half, 17%), or `mixed` (77%).

**How precise are 1,200 playlists?** Per-playlist recall varies a lot (standard deviation
0.15 to 0.27), but the average is tight. On test, `same_artist`'s
recall@100 is 0.265 with a bootstrap 95% interval of [0.251, 0.280], and its lead over
`genre_popularity`, resampled as paired per-playlist differences, is 0.118 [0.105, 0.131].
Paired differences between similar methods are tighter, about ±0.004. Differences under
about 0.01 are noise (`evaluation.metrics.bootstrap_ci`).

## Results

### Baselines (test)

The pipelines in `configs/default.yaml` on the 1,247 test playlists, run once after tuning on
val (`recsys sweep configs/experiments/baselines.yaml --split test`). Features are the
defaults: the Phase 1 fixes plus KISSME fit on the train playlists. Latency is single-threaded
brute force on a laptop.

| pipeline | recall@10 | recall@100 | ndcg@10 | r_precision | coverage@100 | diversity@10 | popularity@10 | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| popularity | 0.0000 | 0.0104 | 0.0000 | 0.0010 | 0.0011 | 0.647 | 97.2 | 1.2 |
| genre_popularity | 0.0309 | 0.1468 | 0.0556 | 0.0463 | 0.0685 | 0.672 | 77.9 | 1.2 |
| content_knn | 0.0004 | 0.0067 | 0.0007 | 0.0009 | 0.1708 | 0.508 | 40.2 | 1.9 |
| hybrid (content_knn + genre_popularity, RRF) | 0.0200 | 0.1002 | 0.0365 | 0.0289 | 0.1494 | 0.650 | 61.3 | 3.1 |
| genre_content | 0.0355 | 0.1564 | 0.0663 | 0.0511 | 0.0730 | 0.530 | 79.4 | 5.9 |
| **same_artist** | 0.0749 | **0.2647** | 0.1306 | 0.1005 | 0.1281 | 0.683 | 67.2 | 1.4 |
| **artist_hybrid** (same_artist + genre_content, RRF) | **0.0804** | **0.2653** | **0.1449** | **0.1069** | 0.1175 | 0.610 | 74.6 | 6.8 |

recall@100 by segment:

| pipeline | one_artist (71) | one_genre (212) | mixed (964) |
|---|---:|---:|---:|
| genre_popularity | 0.398 | 0.296 | 0.096 |
| genre_content | 0.405 | 0.299 | 0.107 |
| same_artist | 0.856 | 0.407 | 0.190 |
| artist_hybrid | 0.828 | 0.455 | 0.182 |

- **Other songs by the seeds' artists are the strongest baseline:** recall@100 0.265, +80%
  over `genre_popularity` (+0.118 [0.105, 0.131]), and more than twice its NDCG@10. On
  single-artist playlists it finds 86% of the held-out songs, but it still leads on mixed
  playlists (0.190 vs. 0.096).
- **Fusing artist and genre retrieval with RRF helps the top of the list only.** NDCG@10 rises
  by 0.014 [0.008, 0.020] (+11%), recall@100 doesn't move (+0.001 [−0.006, 0.007]), and
  single-artist playlists get worse. Unweighted fusion can't tell when to trust which source;
  that is the ranker's job (Phase 3).
- **Sound adds little to genre and popularity.** `genre_content`, the Phase 1 heuristic (sound
  similarity within the seed genres, plus genre-affinity and popularity terms), leads
  `genre_popularity` by 0.010 [0.006, 0.013] (+6%) and by 19% on NDCG@10. Its settings come
  from a grid on val (`configs/experiments/genre_content_tuning.yaml`). The optimum is flat (8
  of 27 settings are within 0.002 of the best, 0.165), and all 8 use a wide kernel (1.0 or
  more) or the largest popularity weight, which gives sound little say.
- **Audio features don't retrieve.** Global `content_knn` and `content_kde` find under 1% of
  held-out songs, and the feature engineering doesn't change that (below).
- **Playlists favour popular songs.** The genre-based methods recommend songs with a mean
  popularity of 76 to 79, and the tuned `genre_content` gives popularity twice the weight of
  genre.

### Feature engineering (val)

`configs/experiments/feature_ablation.yaml` adds the steps the catalog EDA suggested one at a
time, then tries metrics on top of them. Learned metrics are fit on the train playlists.

| features | `genre_content` recall@100 | `genre_content` ndcg@10 | `content_knn` recall@100 |
|---|---:|---:|---:|
| v0: z-scored audio features | 0.1656 | 0.0705 | 0.0107 |
| + impute `tempo == 0` with the genre median | 0.1655 | 0.0705 | 0.0108 |
| + rank-transform the long-tailed features | 0.1676 | 0.0728 | 0.0109 |
| + instrumental flag (the hand-built features) | 0.1665 | 0.0722 | 0.0110 |
| ... with catalog whitening | 0.1647 | 0.0702 | 0.0096 |
| ... with RCA (within-playlist whitening) | 0.1662 | 0.0702 | 0.0111 |
| ... with KISSME per-feature weights (the default) | 0.1643 | 0.0689 | 0.0069 |
| ... with full-matrix KISSME | 0.1659 | 0.0698 | 0.0094 |

- **No step moves `genre_content` beyond noise.** All 14 variants in the sweep score between
  0.162 and 0.168. Against v0, the hand-built features change recall@100 by +0.001
  [−0.001, 0.003], and KISSME on top of them by −0.002 [−0.005, 0.001]. Tuning made the kernel
  wide, so the sound term only separates songs that are otherwise close, and how sound is
  measured barely matters.
- **KISSME learns real structure, but it doesn't pay off yet.** It weights loudness, the
  instrumental flag, and acousticness ([`03_playlists.ipynb`](notebooks/03_playlists.ipynb)),
  and it makes global `content_knn` worse (0.0069 vs. 0.0110): it contrasts same-playlist
  pairs with same-genre pairs, so it is learned for genre-constrained retrieval. The defaults
  keep it, along with the hand-built steps (correct data handling): its distances are a
  candidate ranking feature for Phase 3.
- **Kernel density vs. centroid** (`configs/experiments/aggregation.yaml`): scoring candidates
  by a kernel density over the seeds instead of the distance to their centroid gives the same
  recall@100 (0.164 vs. 0.166), in every segment (mixed playlists 0.113 vs. 0.114), at 3.4×
  the latency (p95 6.1 vs. 1.8 ms). With sound this weak, the seeds' spread adds nothing over
  their mean.

### Candidate retrieval (val)

The ranker can only reorder what retrieval returns, so the recall of the candidate pool caps
the final recall. `recsys candidates -p genre_content -p genre_popularity -p same_artist -p
content_knn -p popularity` measures each generator's recall at several pool budgets, the
recall of their union, and what each generator adds to that union:

| generator | recall@100 | recall@500 | recall@1000 | recall@2000 | candidates | adds@2000 | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| genre_content | 0.162 | 0.363 | 0.481 | 0.598 | 1,992 | +0.016 | 7.2 |
| genre_popularity | 0.152 | 0.347 | 0.455 | 0.570 | 1,992 | +0.013 | 1.8 |
| same_artist | 0.255 | 0.341 | 0.343 | 0.343 | 281 | +0.046 | 1.1 |
| content_knn | 0.006 | 0.029 | 0.053 | 0.096 | 2,000 | +0.018 | 2.5 |
| popularity | 0.010 | 0.095 | 0.213 | 0.353 | 2,000 | +0.075 | 1.7 |
| union | 0.356 | 0.575 | 0.679 | 0.779 | 5,903 | | |

- **Genre doesn't solve retrieval.** 81% of held-out songs are in a seed genre, but that pool
  holds about 8,400 songs, and the top 2,000 of either genre retriever holds 57–60% of the
  held-out songs. Test is within 0.02 of val throughout.
- **Several sources are needed.** `same_artist` reaches a third of held-out songs from about
  280 candidates, and global popularity adds 7% that no genre or artist source finds. Together
  the five reach 78% at 2,000 candidates each.
- **The best retriever isn't in the table yet.** In
  [`03_playlists.ipynb`](notebooks/03_playlists.ipynb), a plain count of how often a song
  shares a train playlist with the seeds puts 43% of held-out songs in its top 100 and 84% in
  its top 1,000, far ahead of every generator here. That is the first thing to build in
  Phase 3.

### Nearest-neighbour index and faster evaluation (val)

**Index** (`index.py`, FAISS). `recsys index-bench` compares exact search with an HNSW graph
index on the catalog's 10-dimensional feature vectors. The queries are the seeds of 300 val
playlists (5,604 queries), searched one at a time on a single thread:

| index | recall@10 | recall@100 | p50 ms (k=100) | p95 ms (k=100) | build s | size MB |
|---|---:|---:|---:|---:|---:|---:|
| exact | 1.000 | 1.000 | 0.382 | 0.392 | 0 | 3.6 |
| HNSW, ef_search 16 | 0.9996 | 0.9999 | 0.041 | 0.047 | 4.8 | 28.0 |
| HNSW, ef_search 64 | 1.000 | 0.9999 | 0.041 | 0.047 | 4.8 | 28.0 |
| HNSW, ef_search 256 | 1.000 | 1.000 | 0.110 | 0.123 | 4.8 | 28.0 |

- **HNSW is about 9× faster per query** and finds all but 0.01% of the true neighbours. The costs
  are a 4.8 s build and an index 8× larger than the raw vectors: at 10 dimensions, the graph's
  links outweigh the vectors themselves.
- **Recall is measured by distance, not track ID.** 6,289 tracks share their feature vector with
  another track, and matching IDs counts those ties as misses (it showed a spurious plateau at
  0.994).
- **Filtered search** (e.g. only the seed genres) has a known failure mode in graph indexes: when
  few vectors are allowed, the walk may never reach them. Below 10,000 allowed vectors, the index
  scans the allowed subset exactly instead.

**End to end** (`configs/experiments/ann.yaml`). With `index: hnsw`, `content_knn` asks the index
for each seed's nearest neighbours (or the centroid's) and scores only that shortlist exactly:

| `content_kde` | recall@100 | p95 ms per playlist |
|---|---:|---:|
| exact | 0.0082 | 27.1 |
| HNSW, 25 neighbours per seed | 0.0085 | 3.4 |
| HNSW, 100 neighbours per seed | 0.0083 | 6.0 |
| HNSW, 400 neighbours per seed | 0.0086 | 16.8 |

- **8× faster with no loss of recall** at 25 neighbours per seed. Global audio retrieval is weak
  on these playlists either way (under 1%), but the same shortlist-then-score pattern is how
  learned embeddings (Phase 4) will be served.
- **`genre_content` keeps exact scoring.** Its pool is several thousand songs, which a
  brute-force scan handles in about 6 ms (p95). The filtered index is ready for a larger
  catalog.

**Faster evaluation.** Profiling showed `scipy.special.logsumexp` taking about three quarters of
the kernel scoring time: its array-API dispatch, not the math. A NumPy version removes that
overhead, with identical results. Sweeps also run variants in parallel worker processes
(`recsys sweep --jobs N`), each caching catalogs and playlists across the variants it handles.
With 8 workers, the feature ablation takes 31 s instead of 95 s. Results are identical; latency
columns are only comparable with `--jobs 1`.

## Project layout

```
configs/default.yaml   data paths, features, benchmark settings, named pipelines
configs/experiments/   sweeps: baselines, genre_content tuning, feature ablation, aggregation,
                       nearest-neighbour index
src/spotify_recsys/
  data/                download.py (kagglehub), preprocess.py (raw CSV -> tracks.parquet),
                       playlists.py (download, match to the catalog, filter, split)
  catalog.py           tracks + feature matrix + genre and artist matrices, by integer index
  features.py          feature engineering: imputation, transforms, flags, learned metrics
  index.py             nearest-neighbour indexes (FAISS exact and HNSW, filtered search)
  candidates/          retrieval stage: popularity, genre popularity, content kNN (centroid
                       or KDE), genre_content (the Phase 1 heuristic), same artist
  ranking/             scoring stage: Ranker, reciprocal rank fusion
  pipeline.py          generators -> ranker -> top-K; builds pipelines and catalogs from config
  evaluation/          metrics.py, evaluate.py (runner), candidates.py (candidate-pool recall,
                       `recsys candidates`)
  experiments.py       config sweeps (`recsys sweep`, optionally in parallel)
  cli.py               the `recsys` command
tests/                 unit + end-to-end tests on a made-up catalog and playlists
notebooks/             01_eda.ipynb (the catalog), 02_pipeline.ipynb (the five stages end to
                       end), 03_playlists.ipynb (the playlists: matching, filters, how they are
                       put together, where held-out songs are)
docs/ROADMAP.md        phased plan
```

**Adding a model:** subclass `CandidateGenerator` (implement `score_all`, or override
`generate` for an ANN index) or `Ranker` (implement `score`). Register it in `pipeline.py`,
add a named pipeline to `configs/default.yaml`, and run `recsys evaluate`. To compare
settings, write an experiment file in `configs/experiments/` and run `recsys sweep`.
