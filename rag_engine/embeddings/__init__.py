"""Turns text into vectors with a pretrained model."""

from rag_engine.embeddings.engine import (
    DEFAULT_MODEL,
    Embedder,
    EmbeddingEngine,
    EmbeddingError,
    normalize_rows,
)

__all__ = ["DEFAULT_MODEL", "Embedder", "EmbeddingEngine", "EmbeddingError", "normalize_rows"]
