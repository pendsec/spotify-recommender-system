# Roadmap

Each phase ends with new rows in the README results table (val during development, test at
milestones) and a short note on what worked and what didn't.

## Phase 0: Foundations ✅

- [x] Download and clean the data: one row per track, genre lists, song-level dedupe key
- [x] A first playlist benchmark, sampled from the catalog's genres (replaced by real
      playlists in Phase 2)
- [x] Metrics: accuracy (Recall, NDCG, R-precision, MRR), beyond accuracy (coverage,
      diversity, popularity), and latency
- [x] Two-stage pipeline interfaces and four baselines (popularity, genre popularity, content
      kNN, RRF hybrid)
- [x] Config-driven pipelines, CLI, tests on a made-up catalog, CI

## Phase 1: EDA, features, and a strong heuristic ✅

*Skills: EDA, feature engineering, experiment hygiene*

- [x] `notebooks/01_eda.ipynb`: duplication, genre overlap, feature distributions and
      correlations, popularity (zeros, genre effects, trends vs. sound), genre separability in
      audio space (neighbor agreement, t-SNE), artists, and explicit content. Its findings
      drive the items below and in later phases.
- [x] Feature engineering in `features.py`, every step configurable and ablated on val
      (`configs/experiments/feature_ablation.yaml`): tempo imputation, rank/log transforms for
      long tails, an instrumental flag, whitening, and learned metrics from the train
      playlists (RCA, KISSME). On the real playlists no step moves `genre_content` beyond
      noise (all variants 0.162–0.168 recall@100); KISSME learns interpretable weights
      (loudness, the instrumental flag, acousticness) that become ranking features in Phase 3.
- [x] `recsys sweep`: config variants and grids from `configs/experiments/`, with results
      saved per run
- [x] Kernel density over the seeds as an alternative to their centroid, for playlists that
      mix styles. On the real playlists the two are equal (0.164 vs. 0.166 recall@100 on val)
      and the centroid is 3.4× faster.
- [x] Genre-constrained content retrieval (`genre_content`): sound similarity within the seed
      genres, plus genre-affinity and popularity terms, tuned on val
      (`configs/experiments/genre_content_tuning.yaml`)
- [x] **Target: beat `genre_popularity`.** Test recall@100 0.156 vs. 0.147 (+6%, paired 95% CI
      [+4%, +9%]), NDCG@10 +19%. Hits are matched at the song level, and lists never repeat a
      song. `song_key` strips re-issue suffixes such as "- Remastered 2011" and "- Radio Edit"

## Phase 2: Candidate generation that scales

*Skills: retrieval, ANN indexes, systems trade-offs*

- [x] Candidate-stage metric (`recsys candidates`): recall of each generator's top n at several
      budgets, of the union, and what each generator adds. Genre doesn't solve retrieval: 81%
      of held-out songs are in a seed genre, and the genre retrievers' top 2,000 hold 57–60%.
      The five generators together reach 78%.
- [x] Same-artist generator: a third of held-out songs among about 280 candidates, and the best
      baseline (0.265 recall@100 on test, +80% over `genre_popularity`). `artist_hybrid` fuses
      it with `genre_content` (RRF): same recall, NDCG@10 +11%.
- [x] Nearest-neighbour index (`index.py`, FAISS): exact and HNSW behind one interface, with
      filtered search and an exact-scan fallback for selective filters. HNSW is about 9× faster
      per query at 99.99%+ recall; `content_knn` with an HNSW shortlist cuts global KDE from
      27 to 3.4 ms p95 per playlist with no loss of recall (`recsys index-bench`,
      `configs/experiments/ann.yaml`)
- [x] Faster evaluation: profiling found SciPy's `logsumexp` dominating kernel scoring; NumPy
      removes that overhead. Sweeps run variants in parallel (`recsys sweep --jobs N`), about
      3× faster on this 8-core laptop.
- [x] Real playlists (`data/playlists.py`, `notebooks/03_playlists.ipynb`): the Spotify
      Playlists dataset (Pichl et al., 2015; CC BY 4.0), matched to the catalog by name and
      first artist, without auto-generated lists, album copies, libraries, and copies of one
      playlist; 8,329 playlists split by user. It replaced the sampled benchmark, whose
      results didn't transfer: the Phase 1 heuristic led `genre_popularity` by 41% there and
      trailed it on real playlists until re-tuned. The Million Playlist Dataset is no longer
      distributed, and its license covered only the 2018 challenge.
- [x] A co-occurrence count over train playlists puts 43% of held-out songs in its top 100
      (`03_playlists.ipynb`), far ahead of every generator so far.
- [ ] Larger catalog: where do brute-force scoring and `genre_content`'s exact pool scan stop
      being enough? The filtered HNSW index is the intended path for genre-constrained
      retrieval at that scale. The Kaggle 600k-track dataset (CDLA-Sharing-1.0, artist-level
      genres) would also triple the matched real playlists (42k with 20+ songs).

## Phase 3: Learning to rank

*Skills: supervised ranking, feature pipelines, leakage control, hyperparameter tuning*

Everything here trains on the train playlists and is judged on val and test. The baselines
to beat are `same_artist` (recall@100) and `artist_hybrid` (NDCG@10).

- [ ] Co-occurrence retrieval first: score songs by how often they share a train playlist with
      the seeds (item-item counts, then normalized variants such as cosine or BM25 weighting).
      The notebook's plain count puts 43% of val held-out songs in its top 100, far ahead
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
      terms, and distances in the KISSME space (it weights loudness and the instrumental
      flag). From the playlists: co-occurrence scores, the number of seeds sharing an artist
      with the candidate, and the playlist's segment signals (top artist and genre shares).
- [ ] Make the sound term's strength learnable, or use an absolute kernel width in KISSME
      space instead of the median heuristic: the width is relative to the seeds' spread, so a
      weak learned metric still gets full influence.
- [ ] Merge genre labels with identical tracks (`singer-songwriter` = `songwriter`), which genre
      affinity currently counts twice
- [ ] LightGBM with the `lambdarank` objective; tune with Optuna on val; SHAP and ablations
- [ ] Pointwise logistic-regression baseline to test whether listwise training actually helps

## Phase 4: Learned embeddings and fine-tuning

*Skills: deep learning (PyTorch), contrastive learning, fine-tuning pretrained models*

- [ ] item2vec: word2vec trained on the `train` playlists (and the small playlists of train
      users that the benchmark leaves out, in `playlist_tracks.parquet`). Compare
      against the co-occurrence counts from Phase 3: embeddings should help most on songs
      with few co-occurrences.
- [ ] Two-tower model: a playlist tower (pooling or attention over the seeds) and an item tower
      (audio features plus genre and artist embeddings), trained with in-batch negatives and
      sampled softmax, served as a retriever through the ANN index
- [ ] Text: embed track, artist, and album names with a pretrained sentence encoder; fine-tune
      it contrastively on playlist co-occurrence; measure the lift over the frozen encoder. The
      EDA suggests the biggest gains in language and regional genres (spanish, swedish, malay,
      turkish), which are the least separable in audio space
- [ ] Key and mode encodings (key on the circle of fifths, major/minor)
- [ ] Playlist names as context: playlist names predict their sound (sleep, study, workout,
      party, metal in `03_playlists.ipynb`), so a name embedding can steer continuation and
      help playlists with few seeds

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
- [ ] Evaluation: (a) constructed intents with known answers (e.g. hold out the high-energy part
      of a playlist and ask for "more energetic"), (b) playlist names as intents: does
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
