"""Retrieval settings and results."""

from dataclasses import dataclass, field
from enum import StrEnum

from rag_engine.chunking.models import Chunk


class RetrievalMode(StrEnum):
    """Which search finds the passages."""

    VECTOR = "vector"
    BM25 = "bm25"
    HYBRID = "hybrid"


@dataclass(frozen=True, slots=True)
class RetrievalConfig:
    """Validated retrieval settings.

    Attributes:
        mode: Which search to use.
        top_k: Most results returned.
        candidate_k: How deep hybrid search looks into each ranking before fusing them.
        rrf_k: The RRF smoothing parameter.
    """

    mode: RetrievalMode = RetrievalMode.HYBRID
    top_k: int = 5
    candidate_k: int = 50
    rrf_k: int = 60

    def __post_init__(self) -> None:
        if self.top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if self.candidate_k < self.top_k:
            raise ValueError("candidate_k cannot be smaller than top_k.")
        if self.rrf_k < 0:
            raise ValueError("rrf_k cannot be negative.")


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """A passage with its rank and every score that led to it.

    ``score`` is the one that decided the order in the chosen mode. Scores of searches that did not
    run, or did not find the passage, are None.
    """

    chunk: Chunk
    rank: int
    score: float
    explanation: str
    vector_score: float | None = None
    vector_rank: int | None = None
    bm25_score: float | None = None
    bm25_rank: int | None = None
    rrf_score: float | None = None
    term_scores: dict[str, float] = field(default_factory=dict)
