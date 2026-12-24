"""Conversations, questions and how their evidence was found."""

import uuid
from datetime import datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import BigInteger, Identity, Index, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.models.base import Base, Identified, Timestamped, owned_by, refers_to


class QueryStatus(StrEnum):
    """The outcome of a query. The first three match the engine's ``AnswerStatus``."""

    ANSWERED = "answered"
    UNVERIFIED = "unverified"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    SEARCH_ONLY = "search_only"


class Conversation(Identified, Timestamped, Base):
    """A chat about one knowledge base."""

    __tablename__ = "conversations"

    knowledge_base_id: Mapped[uuid.UUID] = owned_by("knowledge_bases.id")
    title: Mapped[str] = mapped_column(String(200), default="")


class Message(Base):
    """One message. IDs only grow, so they also give the order."""

    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    conversation_id: Mapped[uuid.UUID] = owned_by("conversations.id")
    role: Mapped[str] = mapped_column(String(20))
    content: Mapped[str] = mapped_column(Text)
    query_id: Mapped[uuid.UUID | None] = refers_to("queries.id")
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())


class Query(Identified, Base):
    """A question or a search, with its settings and result."""

    __tablename__ = "queries"
    __table_args__ = (Index(None, "knowledge_base_id", "created_at"),)

    knowledge_base_id: Mapped[uuid.UUID] = owned_by("knowledge_bases.id")
    conversation_id: Mapped[uuid.UUID | None] = refers_to("conversations.id")
    question: Mapped[str] = mapped_column(Text)
    search_query: Mapped[str] = mapped_column(Text)
    mode: Mapped[str] = mapped_column(String(20))
    top_k: Mapped[int]
    reranked: Mapped[bool]
    model: Mapped[str | None] = mapped_column(String(200))
    status: Mapped[str] = mapped_column(String(30))
    answer: Mapped[str | None] = mapped_column(Text)
    citations: Mapped[list[Any]] = mapped_column(default=list)
    invalid_labels: Mapped[list[Any]] = mapped_column(default=list)
    context_tokens: Mapped[int | None]
    timings_ms: Mapped[dict[str, Any]]
    latency_ms: Mapped[float]
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())


class RetrievalLog(Base):
    """One retrieved passage of a query, with every score. Outlives the passage itself."""

    __tablename__ = "retrieval_logs"

    id: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    query_id: Mapped[uuid.UUID] = owned_by("queries.id")
    chunk_id: Mapped[uuid.UUID | None] = refers_to("chunks.id")
    source_name: Mapped[str] = mapped_column(Text)
    page_start: Mapped[int | None]
    page_end: Mapped[int | None]
    original_rank: Mapped[int]
    final_rank: Mapped[int]
    selected: Mapped[bool]
    vector_rank: Mapped[int | None]
    vector_score: Mapped[float | None]
    bm25_rank: Mapped[int | None]
    bm25_score: Mapped[float | None]
    rrf_score: Mapped[float | None]
    rerank_score: Mapped[float | None]
    term_scores: Mapped[dict[str, Any]]
    explanation: Mapped[str] = mapped_column(Text)
    context_label: Mapped[int | None]
    excluded_reason: Mapped[str | None] = mapped_column(String(30))
