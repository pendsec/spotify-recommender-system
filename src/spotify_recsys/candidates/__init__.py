"""Candidate generators (retrieval stage)."""

from spotify_recsys.candidates.artist import SameArtistGenerator
from spotify_recsys.candidates.base import Candidate, CandidateGenerator
from spotify_recsys.candidates.content import ContentKNNGenerator
from spotify_recsys.candidates.genre_content import GenreContentGenerator
from spotify_recsys.candidates.popularity import GenrePopularityGenerator, PopularityGenerator

__all__ = [
    "Candidate",
    "CandidateGenerator",
    "ContentKNNGenerator",
    "GenreContentGenerator",
    "GenrePopularityGenerator",
    "PopularityGenerator",
    "SameArtistGenerator",
]
