"""Analytics, settings and health."""

import uuid
from datetime import date, datetime

from backend.app.schemas.common import Response


class Activity(Response):
    """Something that happened."""

    kind: str
    """``document``, ``query`` or ``evaluation``."""
    id: uuid.UUID
    title: str
    status: str
    at: datetime


class OverviewResponse(Response):
    """Totals over all knowledge bases of the user."""

    knowledge_bases: int
    documents: int
    chunks: int
    queries: int
    average_latency_ms: float | None
    documents_by_status: dict[str, int]
    strategy_usage: dict[str, int]
    recent_activity: list[Activity]


class ModeUsage(Response):
    """How one retrieval mode was used."""

    mode: str
    queries: int
    average_latency_ms: float


class DayUsage(Response):
    """Queries on one day (UTC)."""

    day: date
    queries: int
    average_latency_ms: float


class RetrievalAnalytics(Response):
    """How searches were made and how they ended."""

    modes: list[ModeUsage]
    reranked_queries: int
    answer_status: dict[str, int]
    queries_per_day: list[DayUsage]
    """The last 30 days, without days that had no queries."""


class PerformanceAnalytics(Response):
    """Where time goes, in milliseconds."""

    average_latency_ms: float | None
    p50_latency_ms: float | None
    p95_latency_ms: float | None
    stages: dict[str, float]
    """Average time of each stage, over the queries that had it."""
    average_indexing_ms: float | None


class EmbeddingSettings(Response):
    """The embedding model. Dimension and limit are unknown until it is loaded."""

    model: str
    dimension: int | None
    max_tokens: int | None


class LLMSettings(Response):
    """The language model provider."""

    provider: str
    base_url: str
    model: str
    context_window: int


class IndexSettings(Response):
    """The user's share of the vector index."""

    vectors: int
    engine: str


class SettingsResponse(Response):
    """The server's configuration, without secrets."""

    version: str
    python: str
    embedding: EmbeddingSettings
    reranker_model: str
    llm: LLMSettings
    bm25_k1: float
    bm25_b: float
    max_file_mb: int
    supported_formats: list[str]
    index: IndexSettings


class ModelsResponse(Response):
    """The models the provider offers."""

    available: bool
    models: list[str]
    error: str | None


class HealthResponse(Response):
    """Whether the parts of the system work."""

    status: str
    version: str
    database: str
    engine: str
    """``loading``, ``ready`` or ``failed``."""
