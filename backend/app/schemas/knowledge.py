"""Knowledge bases, documents and chunks."""

import uuid
from datetime import datetime
from typing import Any, Self

from pydantic import Field, model_validator

from backend.app.schemas.common import Name, Request, Response
from rag_engine.chunking import ChunkingConfig, ChunkingStrategy


class KnowledgeBaseCreate(Request):
    """A new knowledge base."""

    name: Name
    description: str = Field(default="", max_length=2000)
    chunking_strategy: ChunkingStrategy = ChunkingStrategy.RECURSIVE
    chunk_size: int = 800
    chunk_overlap: int = 0

    @model_validator(mode="after")
    def _check_chunking(self) -> Self:
        ChunkingConfig(self.chunking_strategy, self.chunk_size, self.chunk_overlap)
        return self


class KnowledgeBaseUpdate(Request):
    """Changes to a knowledge base. New chunking settings apply to documents indexed later."""

    name: Name | None = None
    description: str | None = Field(default=None, max_length=2000)
    chunking_strategy: ChunkingStrategy | None = None
    chunk_size: int | None = None
    chunk_overlap: int | None = None


class KnowledgeBaseResponse(Response):
    """A knowledge base."""

    id: uuid.UUID
    name: str
    description: str
    chunking_strategy: ChunkingStrategy
    chunk_size: int
    chunk_overlap: int
    document_count: int
    chunk_count: int
    created_at: datetime
    updated_at: datetime


class ReindexResponse(Response):
    """How many documents wait to be indexed again."""

    queued: int


class DocumentResponse(Response):
    """An uploaded document and the state of its index."""

    id: uuid.UUID
    knowledge_base_id: uuid.UUID
    filename: str
    format: str
    size_bytes: int
    sha256: str
    status: str
    error_code: str | None
    error_message: str | None
    details: dict[str, Any]
    warnings: list[str]
    page_count: int | None
    word_count: int | None
    character_count: int | None
    chunk_count: int
    truncated_chunks: int
    chunking: dict[str, Any] | None
    embedding_model: str | None
    index_version: int
    indexing_ms: float | None
    indexed_at: datetime | None
    created_at: datetime
    updated_at: datetime


class ChunkResponse(Response):
    """An indexed chunk."""

    id: uuid.UUID
    document_id: uuid.UUID
    knowledge_base_id: uuid.UUID
    chunk_index: int
    text: str
    char_start: int
    char_end: int
    page_start: int | None
    page_end: int | None
    strategy: str
    created_at: datetime


class ChunkingPreviewRequest(Request):
    """Text to divide: either an uploaded document or pasted text."""

    document_id: uuid.UUID | None = None
    text: str | None = Field(default=None, max_length=100_000)
    strategy: ChunkingStrategy = ChunkingStrategy.RECURSIVE
    chunk_size: int = 800
    overlap: int = 0
    breakpoint_percentile: int = 85

    @property
    def config(self) -> ChunkingConfig:
        """The engine's form of the settings."""
        return ChunkingConfig(
            self.strategy, self.chunk_size, self.overlap, self.breakpoint_percentile
        )

    @model_validator(mode="after")
    def _check(self) -> Self:
        if (self.document_id is None) == (self.text is None):
            raise ValueError("Give either a document_id or a text.")
        if self.text is not None and not self.text.strip():
            raise ValueError("The text is blank.")
        _ = self.config
        return self


class PreviewChunk(Response):
    """A chunk that was not stored."""

    index: int
    text: str
    char_start: int
    char_end: int
    page_start: int | None
    page_end: int | None
    token_count: int


class ChunkingPreviewResponse(Response):
    """How the text would be divided. ``text`` is what the offsets point into."""

    text: str
    is_excerpt: bool
    """Whether only the beginning of a long document was used."""
    chunk_count: int
    average_characters: float
    min_characters: int
    max_characters: int
    max_tokens: int
    """How many tokens of a chunk the embedding model reads."""
    chunks: list[PreviewChunk]
