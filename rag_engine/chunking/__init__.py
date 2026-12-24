"""Splits documents into passages, using four strategies implemented here."""

from rag_engine.chunking.models import Chunk, ChunkingConfig, ChunkingStrategy
from rag_engine.chunking.service import chunk_document

__all__ = ["Chunk", "ChunkingConfig", "ChunkingStrategy", "chunk_document"]
