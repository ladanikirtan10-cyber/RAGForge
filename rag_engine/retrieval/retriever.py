"""Keeps the vector and keyword indexes in step, and searches them."""

import logging
import threading
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from rag_engine.chunking.models import Chunk
from rag_engine.embeddings import Embedder
from rag_engine.retrieval.bm25 import BM25Hit, BM25Index
from rag_engine.retrieval.fusion import reciprocal_rank_fusion
from rag_engine.retrieval.models import RetrievalConfig, RetrievalMode, RetrievedChunk
from rag_engine.vector_store import (
    NumpyVectorStore,
    SearchFilter,
    VectorEntry,
    VectorHit,
    VectorStore,
    VectorStoreError,
)

logger = logging.getLogger(__name__)


class Retriever:
    """Indexes chunks and finds the ones that answer a query.

    Each knowledge base has its own BM25 index. Term statistics therefore never depend on, or
    reveal anything about, the documents of another one.

    Args:
        embedder: Must be the model the vector store was built with.
        vector_store: Where vectors are kept.
        bm25_k1: BM25 term saturation.
        bm25_b: BM25 length normalisation.
    """

    def __init__(
        self,
        embedder: Embedder,
        vector_store: VectorStore,
        *,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
    ) -> None:
        self._embedder = embedder
        self._vectors = vector_store
        self._bm25_options = (bm25_k1, bm25_b)
        BM25Index(*self._bm25_options)  # reports bad parameters now rather than at first use
        self._keywords: dict[str, BM25Index] = {}
        self._chunks: dict[str, Chunk] = {}
        self._lock = threading.RLock()

    @classmethod
    def restore(
        cls,
        embedder: Embedder,
        path: Path,
        chunks: Iterable[Chunk],
        *,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
    ) -> "Retriever":
        """Rebuild a retriever from stored chunks and, where possible, saved vectors.

        ``chunks`` is the truth. Vectors without a chunk are dropped, chunks without a vector are
        embedded, and an index file that is missing, damaged or from another model is replaced.
        """
        try:
            store = NumpyVectorStore.load(path, model_id=embedder.model_id)
        except FileNotFoundError:
            store = NumpyVectorStore(embedder.dimension, embedder.model_id)
        except VectorStoreError as error:
            logger.warning("vector_index_rebuilt", extra={"reason": str(error)})
            store = NumpyVectorStore(embedder.dimension, embedder.model_id)
        retriever = cls(embedder, store, bm25_k1=bm25_k1, bm25_b=bm25_b)
        by_id = {chunk.chunk_id: chunk for chunk in chunks}
        ghosts = [chunk_id for chunk_id in store.chunk_ids() if chunk_id not in by_id]
        store.delete(ghosts)
        missing = [chunk for chunk in by_id.values() if store.get(chunk.chunk_id) is None]
        store.add(retriever._embed(missing))
        retriever._remember(list(by_id.values()))
        if ghosts or missing:
            logger.info("index_repaired", extra={"dropped": len(ghosts), "embedded": len(missing)})
        return retriever

    def index(
        self, chunks: Sequence[Chunk], vectors: Mapping[str, NDArray[np.float32]] | None = None
    ) -> None:
        """Make chunks searchable, replacing everything known about their documents.

        Args:
            chunks: All chunks of one or more documents.
            vectors: Vectors known from an earlier run by chunk ID. The others are computed.
        """
        known = vectors or {}
        # Slow, so searches go on meanwhile.
        entries = self._embed([chunk for chunk in chunks if chunk.chunk_id not in known])
        entries += [
            _entry(chunk, known[chunk.chunk_id]) for chunk in chunks if chunk.chunk_id in known
        ]
        with self._lock:
            for document_id, knowledge_base_id in {
                (chunk.document_id, chunk.knowledge_base_id) for chunk in chunks
            }:
                self.remove_document(document_id, knowledge_base_id)
            self._vectors.add(entries)
            self._remember(chunks)

    def vector(self, chunk_id: str) -> NDArray[np.float32]:
        """Return the vector of an indexed chunk.

        Raises:
            KeyError: If there is no such chunk.
        """
        with self._lock:
            entry = self._vectors.get(chunk_id)
        if entry is None:
            raise KeyError(chunk_id)
        return entry.vector

    def remove_document(self, document_id: str, knowledge_base_id: str) -> None:
        """Forget a document. Unknown documents are ignored."""
        with self._lock:
            self._vectors.delete_where(SearchFilter(knowledge_base_id, [document_id]))
            if knowledge_base_id in self._keywords:
                self._keywords[knowledge_base_id].remove_document(document_id)
            self._forget(lambda chunk: chunk.document_id == document_id)

    def remove_knowledge_base(self, knowledge_base_id: str) -> None:
        """Forget every document of a knowledge base."""
        with self._lock:
            self._vectors.delete_where(SearchFilter(knowledge_base_id))
            self._keywords.pop(knowledge_base_id, None)
            self._forget(lambda chunk: chunk.knowledge_base_id == knowledge_base_id)

    def chunks(self, knowledge_base_id: str) -> list[Chunk]:
        """Return the indexed chunks of a knowledge base."""
        with self._lock:
            return [c for c in self._chunks.values() if c.knowledge_base_id == knowledge_base_id]

    def save(self, path: Path) -> None:
        """Save the vectors. The keyword index is cheap to rebuild from the chunks."""
        self._vectors.save(path)

    def retrieve(
        self,
        query: str,
        knowledge_base_id: str,
        config: RetrievalConfig,
        *,
        document_ids: Collection[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Return the best passages of one knowledge base, best first.

        Args:
            query: The question or search text.
            knowledge_base_id: Where to search.
            config: Mode and sizes.
            document_ids: Search only these documents.

        Raises:
            ValueError: If the query is blank.
        """
        if not query.strip():
            raise ValueError("The query is blank.")
        depth = config.candidate_k if config.mode is RetrievalMode.HYBRID else config.top_k
        query_vector = (
            None if config.mode is RetrievalMode.BM25 else self._embedder.embed_query(query)
        )
        with self._lock:
            vector_hits: list[VectorHit] = []
            if query_vector is not None:
                vector_hits = self._vectors.search(
                    query_vector, depth, SearchFilter(knowledge_base_id, document_ids)
                )
            keyword_hits: list[BM25Hit] = []
            if config.mode is not RetrievalMode.VECTOR and knowledge_base_id in self._keywords:
                keyword_hits = self._keywords[knowledge_base_id].search(
                    query, depth, document_ids=document_ids
                )
            found = {hit.chunk_id for hit in vector_hits} | {hit.chunk_id for hit in keyword_hits}
            chunks = {chunk_id: self._chunks[chunk_id] for chunk_id in found}
        return _combine(chunks, vector_hits, keyword_hits, config)

    def _embed(self, chunks: Sequence[Chunk]) -> list[VectorEntry]:
        vectors = self._embedder.embed_documents([chunk.text for chunk in chunks])
        return [_entry(chunk, vector) for chunk, vector in zip(chunks, vectors, strict=True)]

    def _remember(self, chunks: Sequence[Chunk]) -> None:
        for chunk in chunks:
            if chunk.knowledge_base_id not in self._keywords:
                self._keywords[chunk.knowledge_base_id] = BM25Index(*self._bm25_options)
            self._keywords[chunk.knowledge_base_id].add(
                [(chunk.chunk_id, chunk.document_id, chunk.text)]
            )
            self._chunks[chunk.chunk_id] = chunk

    def _forget(self, matches: Callable[[Chunk], bool]) -> None:
        self._chunks = {key: chunk for key, chunk in self._chunks.items() if not matches(chunk)}


def _entry(chunk: Chunk, vector: NDArray[np.float32]) -> VectorEntry:
    return VectorEntry(chunk.chunk_id, chunk.document_id, chunk.knowledge_base_id, vector)


def _combine(
    chunks: dict[str, Chunk],
    vector_hits: list[VectorHit],
    keyword_hits: list[BM25Hit],
    config: RetrievalConfig,
) -> list[RetrievedChunk]:
    """Order the hits by the score that belongs to the mode, and explain each result."""
    by_vector = {hit.chunk_id: (rank, hit) for rank, hit in enumerate(vector_hits, 1)}
    by_keyword = {hit.chunk_id: (rank, hit) for rank, hit in enumerate(keyword_hits, 1)}
    match config.mode:
        case RetrievalMode.VECTOR:
            scores = {hit.chunk_id: hit.score for hit in vector_hits}
        case RetrievalMode.BM25:
            scores = {hit.chunk_id: hit.score for hit in keyword_hits}
        case RetrievalMode.HYBRID:
            scores = reciprocal_rank_fusion([list(by_vector), list(by_keyword)], config.rrf_k)

    results = []
    for rank, (chunk_id, score) in enumerate(list(scores.items())[: config.top_k], start=1):
        vector_rank, vector_hit = by_vector.get(chunk_id, (None, None))
        keyword_rank, keyword_hit = by_keyword.get(chunk_id, (None, None))
        if config.mode is RetrievalMode.HYBRID:
            explanation = _explain_fusion(vector_rank, keyword_rank, config.rrf_k, score)
        elif keyword_hit:
            terms = sorted(keyword_hit.term_scores.items(), key=lambda pair: -pair[1])
            explanation = "BM25: " + " + ".join(f"{term} {part:.2f}" for term, part in terms)
        else:
            explanation = f"Cosine similarity {score:.4f}"
        results.append(
            RetrievedChunk(
                chunk=chunks[chunk_id],
                rank=rank,
                score=score,
                explanation=explanation,
                vector_score=vector_hit.score if vector_hit else None,
                vector_rank=vector_rank,
                bm25_score=keyword_hit.score if keyword_hit else None,
                bm25_rank=keyword_rank,
                rrf_score=score if config.mode is RetrievalMode.HYBRID else None,
                term_scores=keyword_hit.term_scores if keyword_hit else {},
            )
        )
    return results


def _explain_fusion(vector_rank: int | None, bm25_rank: int | None, k: int, score: float) -> str:
    parts = [
        f"{name} rank {rank} (1/({k}+{rank}))" if rank else f"not found by {name}"
        for name, rank in (("Vector", vector_rank), ("BM25", bm25_rank))
    ]
    return f"{' + '.join(parts)} = {score:.4f}"
