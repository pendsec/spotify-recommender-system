"""The benchmark playlists: the Spotify Playlists dataset, matched to the catalog.

Source: M. Pichl, E. Zangerle, G. Specht, "Towards a Context-Aware Music Recommendation
Approach: What is Hidden in the Playlist Name?", ICDM Workshops 2015. Data on Zenodo
(https://zenodo.org/records/2594557) under CC BY 4.0. About 12.9M rows of (user, artist, track,
playlist name) from 15.9k Spotify users who shared #nowplaying tweets, crawled in 2015.

The file has names, not Spotify IDs. A row matches a catalog track when its normalized track
name (re-issue suffixes stripped, as in `song_key`) and artist equal the track's name and first
credited artist. Where several releases match, the most popular one stands in for the song;
evaluation credits any release of a held-out song anyway. About 9% of rows match, because the
catalog is a genre-stratified sample of 81k songs, not all of Spotify.

Offline evaluation follows the playlist-continuation protocol: the model gets part of each
playlist (the seeds) and is scored on how much of the rest (the held-out songs) it recovers.

From matched playlists to the benchmark (`playlist_table` records why a playlist is left out):

1. A playlist is a (user, name) pair. Each song counts once.
2. Lists that fill themselves are left out: "Starred", "Liked from Radio", and Shazam lists,
   in every language found in the data. So are album copies, which Spotify names
   "Artist – Album" with an en dash.
3. Keep playlists with `min_size` to `max_size` catalog songs and at most `max_tracks` tracks
   in all.
4. Copies keep one playlist: a playlist whose catalog songs overlap an earlier one's (in
   playlist_id order) with Jaccard similarity of at least `max_overlap` is dropped. Copies are
   mostly one public playlist saved, and sometimes edited, by several users. In two splits
   they would reward memorizing the train playlists.
5. Users go to train, val, or test by a hash of their ID, so no user's taste spans two splits.
6. Each playlist is shuffled with its own seed, and the first `seed_fraction` are the seeds.

`segment` groups playlists for analysis: `one_artist` when at least half of the playlist's
songs credit one artist, else `one_genre` when at least half share a catalog genre, else
`mixed`. `genres` holds its two most common genres. Models never see either.
"""

from __future__ import annotations

import hashlib
import re
import shutil
import urllib.request
import zipfile
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from spotify_recsys.catalog import Catalog
from spotify_recsys.config import PlaylistConfig
from spotify_recsys.data.preprocess import normalize, song_name

ZENODO_URL = "https://zenodo.org/records/2594557/files/spotify_playlists.zip?download=1"
ZIP_MD5 = "18b7506ca8c7dc14877c5e1778530f54"
CSV_MEMBER = "spotify_dataset.csv"
COLUMNS = ["user_id", "artistname", "trackname", "playlistname"]

# Normalized names of playlists that Spotify or Shazam fill automatically, in the languages
# that occur in the data. The Polish one keeps the source file's broken quoting.
AUTO_GENERATED = frozenset(
    {
        "starred",
        "liked from radio",
        "favoritas de la radio",
        "curtida no rádio",
        "radio-favorieten",
        "radio-favoriten",
        "scelto dalla radio",
        "favoris des radios",
        "gillat från radio",
        'lubię to" z radia"',
        "my shazam tracks",
        "mis pistas de shazam",
        "mes titres shazam",
        "faixas do shazam",
        "i miei brani di shazam",
        "mijn shazam-nummers",
        "mijn shazam–nummers",
        "meine shazam-titel",
    }
)
ALBUM_COPY = re.compile(r"\S – \S")  # "Artist – Album", with an en dash
SEGMENT_SHARE = 0.5  # share of songs one artist or genre needs for a one_* segment


@dataclass(frozen=True)
class EvalPlaylist:
    playlist_id: str
    segment: str
    genres: tuple[str, ...]
    seed_ids: tuple[str, ...]
    holdout_ids: tuple[str, ...]


def download_playlists(target: Path, force: bool = False) -> Path:
    """Download the dataset's zip from Zenodo (189 MB) and verify its checksum."""
    if target.exists() and not force and _md5(target) == ZIP_MD5:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    with urllib.request.urlopen(ZENODO_URL, timeout=60) as response, open(partial, "wb") as f:
        shutil.copyfileobj(response, f, length=1 << 20)
    if _md5(partial) != ZIP_MD5:
        partial.unlink()
        raise ValueError(f"checksum mismatch for {ZENODO_URL}; try again")
    partial.replace(target)
    return target


def read_playlist_rows(path: Path) -> pd.DataFrame:
    """Every row of the CSV inside the zip, as strings.

    About 11k of the 12.9M lines have unescaped quotes inside a field and can't be parsed;
    they are skipped. Rows without an artist, track, or playlist name are dropped.
    """
    with zipfile.ZipFile(path) as archive, archive.open(CSV_MEMBER) as f:
        rows = pd.read_csv(
            f,
            engine="c",
            escapechar="\\",
            skipinitialspace=True,
            on_bad_lines="skip",
            dtype=str,
        )
    rows.columns = [c.strip().strip('"') for c in rows.columns]
    missing = sorted(set(COLUMNS) - set(rows.columns))
    if missing:
        raise ValueError(f"{path} is missing expected columns: {missing}")
    return rows[COLUMNS].dropna().reset_index(drop=True)


def match_key(track_names: pd.Series, artists: pd.Series) -> pd.Series:
    """Normalized track name (re-issue suffixes stripped) and artist."""
    return song_name(track_names) + " || " + normalize(artists)


def match_to_catalog(rows: pd.DataFrame, tracks: pd.DataFrame) -> pd.DataFrame:
    """One row per (playlist, catalog song), in playlist order of the source file.

    Columns: playlist_id ("<user_id>/<name>"), user_id, name, n_tracks (distinct tracks in the
    source playlist, matched or not), and track_id.
    """
    keys = match_key(tracks["track_name"], tracks["artist_list"].str[0])
    best = (
        tracks.assign(key=keys)
        .sort_values(["popularity", "track_id"], ascending=[False, True], kind="stable")
        .drop_duplicates("key")
        .set_index("key")["track_id"]
    )
    rows = rows.assign(playlist_id=rows["user_id"] + "/" + rows["playlistname"])
    n_tracks = (
        rows.drop_duplicates(["playlist_id", "artistname", "trackname"])
        .groupby("playlist_id")["trackname"]
        .size()
    )
    matched = rows.assign(track_id=match_key(rows["trackname"], rows["artistname"]).map(best))
    matched = matched.dropna(subset=["track_id"]).drop_duplicates(["playlist_id", "track_id"])
    return pd.DataFrame(
        {
            "playlist_id": matched["playlist_id"],
            "user_id": matched["user_id"],
            "name": matched["playlistname"],
            "n_tracks": matched["playlist_id"].map(n_tracks).astype(np.int64),
            "track_id": matched["track_id"],
        }
    ).reset_index(drop=True)


def user_splits(user_ids: pd.Series, config: PlaylistConfig) -> pd.Series:
    """Split per user, from a seeded hash of the user ID: stable as users come and go."""
    names = list(config.splits)
    bounds = np.cumsum([config.splits[s] for s in names])
    unique = pd.Series(user_ids.unique())
    position = unique.map(lambda u: zlib.crc32(f"{config.seed}/{u}".encode()) / 2**32)
    index = np.minimum(np.searchsorted(bounds, position.to_numpy(), side="right"), len(names) - 1)
    split = pd.Series(np.asarray(names)[index], index=unique.to_numpy())
    return user_ids.map(split)


def playlist_table(playlist_tracks: pd.DataFrame, config: PlaylistConfig) -> pd.DataFrame:
    """One row per playlist: user_id, name, n_tracks, n_songs, split, and `excluded`.

    `excluded` names the first filter that leaves the playlist out of the benchmark, and is
    empty for benchmark playlists.
    """
    table = playlist_tracks.groupby("playlist_id", sort=True).agg(
        user_id=("user_id", "first"),
        name=("name", "first"),
        n_tracks=("n_tracks", "first"),
        n_songs=("track_id", "size"),
    )
    table["split"] = user_splits(table["user_id"], config)
    name = normalize(table["name"])
    checks = [
        ("auto-generated", name.isin(AUTO_GENERATED)),
        ("album copy", table["name"].str.contains(ALBUM_COPY)),
        ("too few songs", table["n_songs"] < config.min_size),
        ("too many songs", table["n_songs"] > config.max_size),
    ]
    if config.max_tracks is not None:
        checks.append(("too many tracks", table["n_tracks"] > config.max_tracks))
    table["excluded"] = ""
    for reason, failed in checks:
        table.loc[failed & (table["excluded"] == ""), "excluded"] = reason

    kept = table.index[table["excluded"] == ""]
    table.loc[copies(playlist_tracks, kept, config.max_overlap), "excluded"] = "duplicate"
    return table


def copies(
    playlist_tracks: pd.DataFrame, playlist_ids: pd.Index, max_overlap: float, chunk: int = 1000
) -> pd.Index:
    """Playlists whose songs overlap an earlier playlist's with Jaccard >= `max_overlap`."""
    ids = pd.Index(sorted(playlist_ids))
    rows = playlist_tracks[playlist_tracks["playlist_id"].isin(ids)]
    if rows.empty:
        return ids[:0]
    songs, _ = pd.factorize(rows["track_id"])
    matrix = sparse.csr_matrix(
        (np.ones(len(rows)), (ids.get_indexer(rows["playlist_id"]), songs)),
        shape=(len(ids), songs.max() + 1),
    )
    sizes = np.asarray(matrix.sum(axis=1)).ravel()
    copied = np.zeros(len(ids), dtype=bool)
    for start in range(0, len(ids), chunk):
        stop = min(start + chunk, len(ids))
        shared = (matrix[start:stop] @ matrix.T).toarray()
        jaccard = shared / (sizes[start:stop, None] + sizes[None, :] - shared)
        earlier = np.arange(len(ids))[None, :] < np.arange(start, stop)[:, None]
        copied[start:stop] = ((jaccard >= max_overlap) & earlier).any(axis=1)
    return ids[copied]


def make_benchmark(
    playlist_tracks: pd.DataFrame, catalog: Catalog, config: PlaylistConfig
) -> dict[str, list[EvalPlaylist]]:
    """Benchmark playlists per split, each split into seeds and held-out songs."""
    table = playlist_table(playlist_tracks, config)
    kept = table[table["excluded"] == ""]
    songs = playlist_tracks[playlist_tracks["playlist_id"].isin(kept.index)]
    by_playlist = songs.groupby("playlist_id", sort=True)["track_id"].agg(list)

    splits: dict[str, list[EvalPlaylist]] = {s: [] for s in config.splits}
    for playlist_id, track_ids in by_playlist.items():
        rng = np.random.default_rng([config.seed, zlib.crc32(str(playlist_id).encode())])
        ids = np.asarray(track_ids)[rng.permutation(len(track_ids))]
        n_seeds = min(max(1, round(len(ids) * config.seed_fraction)), len(ids) - 1)
        segment, genres = _segment(catalog, catalog.to_indices(ids))
        splits[kept.at[playlist_id, "split"]].append(
            EvalPlaylist(
                playlist_id=str(playlist_id),
                segment=segment,
                genres=genres,
                seed_ids=tuple(str(t) for t in ids[:n_seeds]),
                holdout_ids=tuple(str(t) for t in ids[n_seeds:]),
            )
        )
    return splits


def _segment(catalog: Catalog, idx: np.ndarray) -> tuple[str, tuple[str, ...]]:
    """The playlist's segment and its two most common genres."""
    genre_counts = np.asarray(catalog.genre_matrix[idx].sum(axis=0)).ravel()
    top_genres = np.argsort(-genre_counts, kind="stable")[:2]
    genres = tuple(str(catalog.genre_names[i]) for i in top_genres if genre_counts[i] > 0)
    needed = SEGMENT_SHARE * len(idx)
    if catalog.artist_matrix[idx].sum(axis=0).max() >= needed:
        return "one_artist", genres
    if genre_counts[top_genres[0]] >= needed:
        return "one_genre", genres
    return "mixed", genres


def save_playlists(playlists: Sequence[EvalPlaylist], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "playlist_id": p.playlist_id,
            "segment": p.segment,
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
            segment=r.segment,
            genres=tuple(r.genres),
            seed_ids=tuple(r.seed_ids),
            holdout_ids=tuple(r.holdout_ids),
        )
        for r in df.itertuples(index=False)
    ]


def _md5(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
