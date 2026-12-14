# Roadmap

Each phase ends with new rows in the README results table (val during development, test at
milestones) and a short note on what worked and what didn't.

## Phase 0: Foundations ✅

- [x] Download and clean the data: one row per track, genre lists, song-level dedupe key
- [x] Synthetic playlist benchmark (train/val/test) with popularity bias and mood coherence
- [x] Metrics: accuracy (Recall, NDCG, R-precision, MRR), beyond accuracy (coverage,
      diversity, popularity), and latency
- [x] Two-stage pipeline interfaces and four baselines (popularity, genre popularity, content
      kNN, RRF hybrid)
- [x] Config-driven pipelines, CLI, tests on a synthetic catalog, CI

## Phase 1: EDA, features, and a strong heuristic ✅

*Skills: EDA, feature engineering, experiment hygiene*

- [x] `notebooks/01_eda.ipynb`: duplication, genre overlap, feature distributions and
      correlations, popularity (zeros, genre effects, trends vs. sound), genre separability in
      audio space (neighbor agreement, t-SNE), artists, explicit content, and a check of the
      benchmark sampler. Its findings drive the items below and in later phases.
- [x] Feature engineering in `features.py`, every step configurable and ablated on val:
      tempo imputation, rank/log transforms for long tails, an instrumental flag, whitening,
      and learned metrics from the train playlists (RCA, KISSME). The hand-built fixes were
      neutral on this benchmark. KISSME with same-genre negatives gave +12% recall@100 (+10%
      on test) and learned weights that recover the benchmark's mood features. Key/mode
      encodings moved to Phase 4: the synthetic benchmark carries no key or mode signal.
- [x] `recsys sweep`: config variants and grids from `configs/experiments/`, with results
      saved per run
- [x] Fix the centroid failure on two-genre playlists: a kernel density over the seeds. Two-genre
      recall@100 +16%, single-genre +2%
- [x] Genre-constrained content retrieval (`genre_content`): sound similarity within the seed
      genres, plus genre-affinity and popularity terms
- [x] **Target: beat `genre_popularity`.** Test recall@100 0.244 vs. 0.174 (+41%), NDCG@10
      0.063 vs. 0.038 (current benchmark). Hits are now matched at the song level, and lists never repeat a song
- [x] Sensitivity check (`configs/experiments/sensitivity.yaml`): the rankings hold wherever
      playlists are coherent in mood. With weak or no mood coherence, `genre_content`'s
      hand-tuned balance of sound and popularity stops transferring and it can trail
      `genre_popularity` by up to 9%. KISSME fails safe: zero weights in every setting with no
      mood signal.
- [x] Benchmark clean-up between phases (re-draws every playlist, so all Phase 1 numbers were
      regenerated): the sampler treats genre labels with identical tracks (`singer-songwriter`,
      `songwriter`) as one genre, and `song_key` strips re-issue suffixes such as
      "- Remastered 2011" and "- Radio Edit" (253 fewer distinct songs)

## Phase 2: Candidate generation that scales

*Skills: retrieval, ANN indexes, systems trade-offs*

- [x] Candidate-stage metric (`recsys candidates`): recall of each generator's top n at several
      budgets, of the union, and what each generator adds. Synthetic finding: every held-out
      song is in a seed genre, and `genre_content` puts 86% of them in its top 1,000 and 97% in
      its top 2,000, so no other source helps at a fixed pool size. Real playlists overturned
      this (below).
- [x] Same-artist generator: precise (a quarter of held-out songs among about 360 candidates)
      but redundant with `genre_content` on the synthetic benchmark. On real playlists it is
      the best baseline.
      Genre co-occurrence was dropped: it can only retrieve tracks outside the seed genres,
      where this benchmark has no held-out songs.
- [x] Nearest-neighbour index (`index.py`, FAISS): exact and HNSW behind one interface, with
      filtered search and an exact-scan fallback for selective filters. HNSW is about 9× faster
      per query at 99.99%+ recall; `content_knn` with an HNSW shortlist cuts global KDE from
      20.5 to 1.7 ms p95 per playlist with no loss of recall (`recsys index-bench`,
      `configs/experiments/ann.yaml`)
- [x] Faster evaluation: profiling found SciPy's `logsumexp` dominating kernel scoring; NumPy
      halves `genre_content`'s time per playlist. Sweeps run variants in parallel
      (`recsys sweep --jobs N`), about 3× faster on this 8-core laptop.
- [x] Real playlists (`data/real_playlists.py`, `notebooks/03_real_playlists.ipynb`): the
      Spotify Playlists dataset (Pichl et al., 2015; CC BY 4.0), matched to the catalog by
      name and first artist, without auto-generated lists, album copies, libraries, and
      copies of one playlist; 8,329 playlists split by user. It is now the default benchmark
      (`--benchmark real`); the synthetic one stays as a controlled testbed. The Million
      Playlist Dataset is no longer distributed, and its license covered only the 2018
      challenge.
- [x] Baselines and retrieval re-run on real playlists. The Phase 1 heuristic's lead is gone
      (−0.005 recall@100 vs. `genre_popularity` on test; +6% after re-tuning on real val).
      `same_artist` is the best baseline (0.265 recall@100, +80%). Retrieval is no longer
      solved by genre: 81% of held-out songs are in a seed genre, and the genre retrievers'
      top 2,000 hold 55–57%. A co-occurrence count over train playlists puts 43% in its top 100.
- [ ] Larger catalog: where do brute-force scoring and `genre_content`'s exact pool scan stop
      being enough? The filtered HNSW index is the intended path for genre-constrained
      retrieval at that scale. The Kaggle 600k-track dataset (CDLA-Sharing-1.0, artist-level
      genres) would also triple the matched real playlists (42k with 20+ songs).

## Phase 3: Learning to rank

*Skills: supervised ranking, feature pipelines, leakage control, hyperparameter tuning*

Everything here trains on the real train playlists and is judged on real val and test. The
baselines to beat are `same_artist` (recall@100) and `artist_hybrid` (NDCG@10).

- [ ] Co-occurrence retrieval first: score songs by how often they share a train playlist with
      the seeds (item-item counts, then normalized variants such as cosine or BM25 weighting).
      The notebook's plain count puts 43% of real val held-out songs in its top 100, far ahead
      of every current generator. Measure it with `recsys candidates` next to `same_artist`
      and the genre retrievers, then decide the candidate pool.
- [ ] Training data from the `train` playlists: one row per (playlist, candidate) from the
      candidate pool, labeled 1 if the candidate is in the holdout. Retrieval supplies hard
      negatives for free.
- [ ] Features: retrieval score and rank per source, distance to the seed centroid and to the
      nearest seed, per-feature deltas vs. the playlist mean and std, genre affinity, artist
      overlap, popularity, explicit, duration. From the EDA: song-level popularity (max over a
      song's copies) with a zero-popularity flag, popularity percentile within the genre, and
      the genre's audio separability. From Phase 1: the `genre_content` score and its three
      terms, and distances in the KISSME space (re-fit on real playlists, it weights loudness
      and the instrumental flag). From the real playlists: co-occurrence scores, the number of
      seeds sharing an artist with the candidate, and the playlist's segment signals (top
      artist and genre shares).
- [ ] Make the sound term's strength learnable, or use an absolute kernel width in KISSME
      space instead of the median heuristic. The Phase 1 sensitivity check found that a weak
      but nonzero learned metric still gets full influence.
- [ ] Re-run the synthetic sensitivity grid with the learned ranker. The Phase 1 check showed
      that fixed combination weights don't transfer when the mix of signals changes, and the
      real playlists confirmed it; a ranker trained on each variant's train playlists should
      adapt
- [ ] LightGBM with the `lambdarank` objective; tune with Optuna on val; SHAP and ablations
- [ ] Pointwise logistic-regression baseline to test whether listwise training actually helps

## Phase 4: Learned embeddings and fine-tuning

*Skills: deep learning (PyTorch), contrastive learning, fine-tuning pretrained models*

- [ ] item2vec: word2vec trained on the real `train` playlists (and the small playlists of
      train users that the benchmark leaves out, in `real_playlist_tracks.parquet`). Compare
      against the co-occurrence counts from Phase 3: embeddings should help most on songs
      with few co-occurrences.
- [ ] Two-tower model: a playlist tower (pooling or attention over the seeds) and an item tower
      (audio features plus genre and artist embeddings), trained with in-batch negatives and
      sampled softmax, served as a retriever through the ANN index
- [ ] Text: embed track, artist, and album names with a pretrained sentence encoder; fine-tune
      it contrastively on playlist co-occurrence; measure the lift over the frozen encoder. The
      EDA suggests the biggest gains in language and regional genres (spanish, swedish, malay,
      turkish), which are the least separable in audio space
- [ ] Key and mode encodings (key on the circle of fifths, major/minor), now testable on real
      playlists
- [ ] Playlist names as context: the real playlists' names predict their sound (sleep, study,
      workout, party, metal in `03_real_playlists.ipynb`), so a name embedding can steer
      continuation and help playlists with few seeds

## Phase 5: Agentic recommendations with an LLM

*Skills: LLM tool use, agent design, LLM evaluation*

- [ ] Natural-language steering on top of the pipeline, e.g. "keep the vibe, but more upbeat
      and no explicit tracks"
- [ ] Tools that wrap existing components: `search_tracks`, `describe_playlist` (genre and
      feature profile), `retrieve_candidates(strategy, filters)`, `rank_candidates`,
      `get_track_details`. The agent chooses strategies and filters; the ranker still does the
      scoring.
- [ ] Claude via tool use in the Anthropic Python SDK (default model `claude-opus-5-5`). The
      agent loop runs locally, so tools call the in-process models and the agent can be
      evaluated offline on the same benchmark. If you'd rather have Anthropic host the loop,
      Managed Agents is an alternative.
- [ ] LLM reranking with explanations for the top N; compare against LTR on the same benchmark,
      including cost and latency per request
- [ ] Evaluation: (a) synthetic intents with known answers (e.g. hold out the high-energy part
      of a playlist and ask for "more energetic"), (b) real playlist names as intents: does
      "something for a run" move recommendations toward the audio profile of real workout
      playlists?, (c) the rate at which constraints such as filters are respected, (d) an LLM
      judge with a rubric, checked against a small hand-labeled set

## Phase 6: Productionization

*Skills: serving, MLOps*

- [ ] FastAPI `/recommend` service in Docker; load test for p50/p95 latency
- [ ] MLflow experiment tracking in place of the JSON run folders; a model registry for the
      ranker
- [ ] Demo UI (Streamlit or Gradio)
- [ ] Monitoring and online plan: feature drift checks, and an A/B test design with guardrail
      metrics
