"""BM25 keyword search, implemented from its formula.

    score(q, d) = Σ  idf(t) · tf(t, d) · (k1 + 1) / (tf(t, d) + k1 · (1 - b + b · |d| / avgdl))
                 t∈q

    idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))

N is the number of chunks, df(t) how many contain t, tf(t, d) how often t occurs in d, |d| the
number of terms in d and avgdl its average. The "1 +" in the idf keeps it positive for terms that
occur in more than half of the chunks.
"""

import math
from collections import Counter
from collections.abc import Collection, Iterable
from dataclasses import dataclass

from rag_engine.retrieval.tokenizer import STOP_WORDS, tokenize


@dataclass(frozen=True, slots=True)
class BM25Hit:
    """A search result, with the share each query term has in the score."""

    chunk_id: str
    score: float
    term_scores: dict[str, float]


class BM25Index:
    """An inverted index that can be edited without being rebuilt.

    Args:
        k1: How quickly repeating a term stops adding to the score. 0 ignores repetition.
        b: How strongly long chunks are held back, from 0 (not at all) to 1 (fully).
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        if k1 < 0:
            raise ValueError("k1 cannot be negative.")
        if not 0 <= b <= 1:
            raise ValueError("b must be between 0 and 1.")
        self._k1 = k1
        self._b = b
        self._postings: dict[str, dict[str, int]] = {}  # term -> chunk ID -> term frequency
        self._terms: dict[str, tuple[str, ...]] = {}  # chunk ID -> distinct terms, for removal
        self._lengths: dict[str, int] = {}
        self._document_of: dict[str, str] = {}
        self._chunks_of: dict[str, set[str]] = {}
        self._total_length = 0

    def __len__(self) -> int:
        return len(self._lengths)

    def add(self, chunks: Iterable[tuple[str, str, str]]) -> None:
        """Add ``(chunk_id, document_id, text)`` items.

        Raises:
            ValueError: If a chunk ID is already present.
        """
        for chunk_id, document_id, text in chunks:
            if chunk_id in self._lengths:
                raise ValueError(f"Chunk {chunk_id} is already in the index.")
            frequencies = Counter(tokenize(text))
            for term, frequency in frequencies.items():
                self._postings.setdefault(term, {})[chunk_id] = frequency
            self._terms[chunk_id] = tuple(frequencies)
            self._lengths[chunk_id] = frequencies.total()
            self._total_length += frequencies.total()
            self._document_of[chunk_id] = document_id
            self._chunks_of.setdefault(document_id, set()).add(chunk_id)

    def remove_document(self, document_id: str) -> None:
        """Remove every chunk of a document. Unknown documents are ignored."""
        for chunk_id in self._chunks_of.pop(document_id, ()):
            for term in self._terms.pop(chunk_id):
                postings = self._postings[term]
                del postings[chunk_id]
                if not postings:
                    del self._postings[term]
            self._total_length -= self._lengths.pop(chunk_id)
            del self._document_of[chunk_id]

    def search(
        self, query: str, top_k: int, *, document_ids: Collection[str] | None = None
    ) -> list[BM25Hit]:
        """Return the best-scoring chunks that contain at least one query term, best first.

        Very common English words in the query are ignored, unless it has no other words.

        Args:
            query: The search text.
            top_k: Most results returned.
            document_ids: Only return chunks of these documents. Term statistics still come from
                the whole index, so filtering never changes a score.
        """
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        terms = dict.fromkeys(tokenize(query))
        terms = {term: None for term in terms if term not in STOP_WORDS} or terms
        by_chunk: dict[str, dict[str, float]] = {}
        for term in terms:
            postings = self._postings.get(term)
            if not postings:
                continue
            idf = self._idf(len(postings))
            for chunk_id, frequency in postings.items():
                if document_ids is None or self._document_of[chunk_id] in document_ids:
                    by_chunk.setdefault(chunk_id, {})[term] = idf * self._saturation(
                        frequency, self._lengths[chunk_id]
                    )
        hits = [
            BM25Hit(chunk_id, sum(term_scores.values()), term_scores)
            for chunk_id, term_scores in by_chunk.items()
        ]
        hits.sort(key=lambda hit: (-hit.score, hit.chunk_id))
        return hits[:top_k]

    def _idf(self, document_frequency: int) -> float:
        count = len(self._lengths)
        return math.log(1 + (count - document_frequency + 0.5) / (document_frequency + 0.5))

    def _saturation(self, frequency: int, length: int) -> float:
        average = self._total_length / len(self._lengths)
        norm = self._k1 * (1 - self._b + self._b * length / average)
        return frequency * (self._k1 + 1) / (frequency + norm)
