"""Shortcuts for building engine objects in tests."""

from rag_engine.chunking import Chunk, ChunkingStrategy
from rag_engine.retrieval import RetrievedChunk


def make_chunk(chunk_id, text, *, document="d1", start=0, page=None, knowledge_base="kb"):
    return Chunk(
        chunk_id=chunk_id,
        document_id=document,
        knowledge_base_id=knowledge_base,
        index=0,
        text=text,
        char_start=start,
        char_end=start + len(text),
        page_start=page,
        page_end=page,
        strategy=ChunkingStrategy.RECURSIVE,
    )


def make_candidate(rank, chunk, **scores):
    return RetrievedChunk(chunk=chunk, rank=rank, score=1 / rank, explanation="", **scores)
