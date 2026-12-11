"""Candidate generators (retrieval stage)."""

from spotify_recsys.candidates.base import Candidate, CandidateGenerator
from spotify_recsys.candidates.content import ContentKNNGenerator
from spotify_recsys.candidates.popularity import GenrePopularityGenerator, PopularityGenerator

__all__ = [
    "Candidate",
    "CandidateGenerator",
    "ContentKNNGenerator",
    "GenrePopularityGenerator",
    "PopularityGenerator",
]
