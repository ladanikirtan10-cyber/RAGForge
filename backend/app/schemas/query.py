"""Questions, answers, evidence and conversations."""

import uuid
from datetime import datetime

from pydantic import Field

from backend.app.schemas.common import Question, Request, Response
from rag_engine.retrieval import RetrievalMode


class Preferences(Request):
    """Retrieval and answer settings of a user."""

    mode: RetrievalMode = RetrievalMode.HYBRID
    top_k: int = Field(default=5, ge=1, le=50)
    candidate_k: int = Field(default=50, ge=1, le=200)
    rrf_k: int = Field(default=60, ge=0, le=1000)
    rerank: bool = True
    rerank_candidates: int = Field(default=20, ge=1, le=100)
    max_context_tokens: int = Field(default=2000, ge=50, le=100_000)
    min_rerank_score: float = Field(default=-5.0, ge=-20, le=20)
    min_similarity: float = Field(default=0.2, ge=-1, le=1)
    temperature: float = Field(default=0.1, ge=0, le=2)
    model: str | None = Field(default=None, max_length=200)
    """A model of the Ollama server. Empty means the one configured on the server."""


class QueryRequest(Request):
    """A question. Settings left out come from the user's preferences."""

    knowledge_base_id: uuid.UUID
    question: Question
    conversation_id: uuid.UUID | None = None
    document_ids: list[uuid.UUID] | None = Field(default=None, min_length=1, max_length=500)
    generate: bool = True
    """False only searches, without writing an answer."""
    mode: RetrievalMode | None = None
    top_k: int | None = Field(default=None, ge=1, le=50)
    candidate_k: int | None = Field(default=None, ge=1, le=200)
    rrf_k: int | None = Field(default=None, ge=0, le=1000)
    rerank: bool | None = None
    model: str | None = Field(default=None, max_length=200)


class CitationResponse(Response):
    """A cited passage. ``text`` is null once its document has been deleted or indexed again."""

    label: int
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    source_name: str
    page_start: int | None
    page_end: int | None
    text: str | None


class QueryResponse(Response):
    """A question and its answer. ``answer`` was written by a model; citations are evidence."""

    id: uuid.UUID
    knowledge_base_id: uuid.UUID
    conversation_id: uuid.UUID | None
    question: str
    search_query: str
    mode: RetrievalMode
    top_k: int
    reranked: bool
    model: str | None
    status: str
    answer: str | None
    citations: list[CitationResponse]
    invalid_labels: list[int]
    """Citations the model invented. They were removed from the answer."""
    context_tokens: int | None
    timings_ms: dict[str, float]
    latency_ms: float
    created_at: datetime


class PassageResponse(Response):
    """A retrieved passage with every score that led to its position."""

    chunk_id: uuid.UUID | None
    text: str | None
    source_name: str
    page_start: int | None
    page_end: int | None
    original_rank: int
    final_rank: int
    selected: bool
    vector_rank: int | None
    vector_score: float | None
    bm25_rank: int | None
    bm25_score: float | None
    rrf_score: float | None
    rerank_score: float | None
    term_scores: dict[str, float]
    explanation: str
    in_context: bool
    context_label: int | None
    excluded_reason: str | None


class RetrievalResponse(Response):
    """How the evidence for a query was found, best passage first."""

    query_id: uuid.UUID
    question: str
    search_query: str
    mode: RetrievalMode
    reranked: bool
    timings_ms: dict[str, float]
    passages: list[PassageResponse]


class ConversationCreate(Request):
    """A new conversation."""

    knowledge_base_id: uuid.UUID
    title: str = Field(default="", max_length=200)


class ConversationResponse(Response):
    """A conversation."""

    id: uuid.UUID
    knowledge_base_id: uuid.UUID
    title: str
    message_count: int
    created_at: datetime
    updated_at: datetime


class MessageResponse(Response):
    """A message. Answers come with the query that holds their evidence."""

    id: int
    role: str
    content: str
    query: QueryResponse | None
    created_at: datetime


class ConversationDetail(ConversationResponse):
    """A conversation with its messages, oldest first."""

    messages: list[MessageResponse]
