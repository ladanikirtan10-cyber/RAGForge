"""Knowledge bases, their documents, and what was made from them."""

import uuid
from datetime import datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import CheckConstraint, ForeignKey, Index, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.models.base import Base, Identified, Timestamped, owned_by


class DocumentStatus(StrEnum):
    """Where a document is on its way into the index."""

    PENDING = "pending"
    PROCESSING = "processing"
    INDEXED = "indexed"
    FAILED = "failed"


class KnowledgeBase(Identified, Timestamped, Base):
    """A set of documents that is searched together. The chunking settings are for new indexing."""

    __tablename__ = "knowledge_bases"
    __table_args__ = (UniqueConstraint("user_id", "name"),)

    user_id: Mapped[uuid.UUID] = owned_by("users.id")
    name: Mapped[str] = mapped_column(String(120))
    description: Mapped[str] = mapped_column(Text, default="")
    chunking_strategy: Mapped[str] = mapped_column(String(20))
    chunk_size: Mapped[int]
    chunk_overlap: Mapped[int]


class Document(Identified, Timestamped, Base):
    """An uploaded file. ``chunking`` and ``embedding_model`` are those of the current index."""

    __tablename__ = "documents"
    __table_args__ = (
        UniqueConstraint("knowledge_base_id", "sha256"),
        CheckConstraint("status IN ('pending', 'processing', 'indexed', 'failed')", name="status"),
        Index(None, "status"),
    )

    knowledge_base_id: Mapped[uuid.UUID] = owned_by("knowledge_bases.id")
    filename: Mapped[str] = mapped_column(Text)
    format: Mapped[str] = mapped_column(String(10))
    size_bytes: Mapped[int]
    sha256: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(20), default=DocumentStatus.PENDING.value)
    error_code: Mapped[str | None] = mapped_column(String(50))
    error_message: Mapped[str | None] = mapped_column(Text)
    details: Mapped[dict[str, Any]] = mapped_column(default=dict)
    """Title, author and other facts the file states about itself."""
    warnings: Mapped[list[Any]] = mapped_column(default=list)
    page_count: Mapped[int | None]
    word_count: Mapped[int | None]
    character_count: Mapped[int | None]
    chunk_count: Mapped[int] = mapped_column(default=0)
    truncated_chunks: Mapped[int] = mapped_column(default=0)
    chunking: Mapped[dict[str, Any] | None]
    embedding_model: Mapped[str | None] = mapped_column(String(300))
    index_version: Mapped[int] = mapped_column(default=0)
    indexing_ms: Mapped[float | None]
    indexed_at: Mapped[datetime | None]


class DocumentFile(Base):
    """The uploaded file itself. Only stateless servers keep it here, others on their disk."""

    __tablename__ = "document_files"

    document_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), primary_key=True
    )
    content: Mapped[bytes]


class ChunkRow(Base):
    """A passage. Its ID also identifies its vector in the index file."""

    __tablename__ = "chunks"
    __table_args__ = (UniqueConstraint("document_id", "chunk_index"),)

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True)
    document_id: Mapped[uuid.UUID] = owned_by("documents.id")
    knowledge_base_id: Mapped[uuid.UUID] = owned_by("knowledge_bases.id")
    chunk_index: Mapped[int]
    text: Mapped[str] = mapped_column(Text)
    char_start: Mapped[int]
    char_end: Mapped[int]
    page_start: Mapped[int | None]
    page_end: Mapped[int | None]
    strategy: Mapped[str] = mapped_column(String(20))
    created_at: Mapped[datetime]


class EmbeddingRow(Identified, Base):
    """Which model made the vector of a chunk.

    The vector itself is in the index file, and only stateless servers keep it here.
    """

    __tablename__ = "embeddings"
    __table_args__ = (UniqueConstraint("chunk_id", "model", "index_version"),)

    chunk_id: Mapped[uuid.UUID] = owned_by("chunks.id")
    model: Mapped[str] = mapped_column(String(300))
    dimension: Mapped[int]
    index_version: Mapped[int]
    created_at: Mapped[datetime]
    vector: Mapped[bytes | None]
    """32-bit floats, lowest byte first."""
