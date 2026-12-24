"""Candidate ordering around a passage scorer."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from rag_engine.chunking.models import Chunk
from rag_engine.reranking.cross_encoder import PassageScorer, RerankingError
from rag_engine.retrieval.models import RetrievedChunk


@dataclass(frozen=True, slots=True)
class RankedPassage:
    """A retrieved passage in its final position. The score is None without reranking."""

    retrieved: RetrievedChunk
    final_rank: int
    rerank_score: float | None

    @property
    def chunk(self) -> Chunk:
        """The passage itself."""
        return self.retrieved.chunk

    @property
    def original_rank(self) -> int:
        """The position retrieval gave it."""
        return self.retrieved.rank


def rerank(
    query: str, candidates: Sequence[RetrievedChunk], scorer: PassageScorer, *, top_n: int
) -> list[RankedPassage]:
    """Score every candidate against the query and return the best ``top_n``.

    Equal scores keep the order retrieval gave them.

    Raises:
        RerankingError: If the scorer fails to give one finite score per candidate.
    """
    if not candidates:
        return []
    scores = scorer.score(query, [candidate.chunk.text for candidate in candidates])
    if len(scores) != len(candidates) or not all(math.isfinite(score) for score in scores):
        raise RerankingError("The reranking model did not give one finite score per passage.")
    ordered = sorted(
        zip(candidates, scores, strict=True), key=lambda pair: (-pair[1], pair[0].rank)
    )
    return [
        RankedPassage(candidate, final_rank, score)
        for final_rank, (candidate, score) in enumerate(ordered[:top_n], start=1)
    ]


def without_reranking(candidates: Sequence[RetrievedChunk], *, top_n: int) -> list[RankedPassage]:
    """Return the first ``top_n`` candidates in the order retrieval gave them."""
    return [
        RankedPassage(candidate, final_rank, None)
        for final_rank, candidate in enumerate(candidates[:top_n], start=1)
    ]
