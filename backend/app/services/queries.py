"""Answers questions and records how."""

import logging
import uuid
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.errors import not_found
from backend.app.database.session import Sessions
from backend.app.models import (
    ChunkRow,
    Conversation,
    Document,
    Message,
    Query,
    QueryStatus,
    RetrievalLog,
    User,
)
from backend.app.schemas.query import (
    CitationResponse,
    PassageResponse,
    Preferences,
    QueryRequest,
    QueryResponse,
    RetrievalResponse,
)
from backend.app.services.access import get_conversation, get_knowledge_base
from backend.app.services.engine import EngineHost
from rag_engine.generation import BuiltContext, ChatMessage, ContextConfig, GenerationConfig
from rag_engine.pipeline import RAGAnswer, RAGConfig, RAGPipeline, SearchTrace
from rag_engine.retrieval import RetrievalConfig

logger = logging.getLogger(__name__)

_HISTORY = 6


def rag_config(preferences: Preferences, settings: Settings) -> RAGConfig:
    """Translate a user's settings into the engine's."""
    return RAGConfig(
        retrieval=RetrievalConfig(
            mode=preferences.mode,
            top_k=preferences.top_k,
            candidate_k=max(preferences.candidate_k, preferences.top_k),
            rrf_k=preferences.rrf_k,
        ),
        rerank=preferences.rerank,
        rerank_candidates=preferences.rerank_candidates,
        context=ContextConfig(
            max_tokens=preferences.max_context_tokens,
            min_rerank_score=preferences.min_rerank_score,
            min_similarity=preferences.min_similarity,
        ),
        generation=GenerationConfig(
            temperature=preferences.temperature, context_window=settings.llm_context_window
        ),
    )


@dataclass(frozen=True)
class PreparedQuery:
    """A question with everything it needs, checked and read from the database."""

    request: QueryRequest
    config: RAGConfig
    pipeline: RAGPipeline
    model: str
    source_names: dict[str, str]
    history: list[ChatMessage]
    document_ids: list[str] | None


class QueryService:
    """Runs queries. No database connection is held while a model works."""

    def __init__(self, settings: Settings, sessions: Sessions, host: EngineHost) -> None:
        self._settings = settings
        self._sessions = sessions
        self._host = host

    def prepare(self, user: User, request: QueryRequest) -> PreparedQuery:
        """Check that the user may ask this, and collect what the engine needs."""
        chosen = {
            name: value
            for name in Preferences.model_fields
            if (value := getattr(request, name, None)) is not None
        }
        preferences = Preferences(**(user.preferences | chosen))
        history: list[ChatMessage] = []
        with self._sessions() as session:
            get_knowledge_base(session, user, request.knowledge_base_id)
            if request.conversation_id:
                conversation = get_conversation(session, user, request.conversation_id)
                if conversation.knowledge_base_id != request.knowledge_base_id:
                    raise not_found("Conversation in this knowledge base")
                history = _history(session, conversation.id)
            names = session.execute(
                select(Document.id, Document.filename).where(
                    Document.knowledge_base_id == request.knowledge_base_id
                )
            )
            source_names = {str(document_id): name for document_id, name in names}
        engine = self._host.get()
        engine.refresh(request.knowledge_base_id)
        pipeline, model = engine.pipeline(preferences.model)
        return PreparedQuery(
            request=request,
            config=rag_config(preferences, self._settings),
            pipeline=pipeline,
            model=model,
            source_names=source_names,
            history=history,
            document_ids=[str(i) for i in request.document_ids] if request.document_ids else None,
        )

    def run(self, prepared: PreparedQuery) -> QueryResponse:
        """Answer the question, or only search, and return the stored result."""
        if not prepared.request.generate:
            return self._search(prepared)
        for event in self.stream(prepared):
            if isinstance(event, QueryResponse):
                return event
        raise RuntimeError("The answer stream ended without a result.")

    def stream(self, prepared: PreparedQuery) -> Iterator[str | QueryResponse]:
        """Yield pieces of the answer, then the stored result."""
        request = prepared.request
        if not request.generate:
            yield self._search(prepared)
            return
        for event in prepared.pipeline.stream_answer(
            request.question,
            str(request.knowledge_base_id),
            prepared.config,
            source_names=prepared.source_names,
            history=prepared.history,
            document_ids=prepared.document_ids,
        ):
            yield event if isinstance(event, str) else self._store_answer(prepared, event)

    def _search(self, prepared: PreparedQuery) -> QueryResponse:
        question = prepared.request.question
        trace = prepared.pipeline.search(
            question,
            str(prepared.request.knowledge_base_id),
            prepared.config,
            document_ids=prepared.document_ids,
        )
        query = _new_query(prepared, trace.timings_ms)
        query.search_query = question
        query.status = QueryStatus.SEARCH_ONLY
        return self._store(prepared, query, trace, None)

    def _store_answer(self, prepared: PreparedQuery, answer: RAGAnswer) -> QueryResponse:
        query = _new_query(prepared, answer.timings_ms)
        query.search_query = answer.search_query
        query.status = answer.status.value
        query.answer = answer.text
        query.model = prepared.model
        query.context_tokens = answer.context.token_count
        query.invalid_labels = answer.invalid_labels
        query.citations = [
            {
                "label": citation.label,
                "chunk_id": citation.chunk_id,
                "document_id": citation.document_id,
                "source_name": citation.source_name,
                "page_start": citation.page_start,
                "page_end": citation.page_end,
            }
            for citation in answer.citations
        ]
        return self._store(prepared, query, answer.trace, answer.context)

    def _store(
        self,
        prepared: PreparedQuery,
        query: Query,
        trace: SearchTrace,
        context: BuiltContext | None,
    ) -> QueryResponse:
        with self._sessions.begin() as session:
            # The conversation or knowledge base may be gone by now.
            if query.conversation_id and not session.get(
                Conversation, query.conversation_id, with_for_update=True
            ):
                query.conversation_id = None
            session.add(query)
            session.flush()
            session.add_all(_retrieval_logs(session, query.id, prepared, trace, context))
            if query.conversation_id and query.answer:
                _append_messages(session, query)
        logger.info(
            "query_finished",
            extra={"query_id": query.id, "status": query.status, "ms": round(query.latency_ms)},
        )
        with self._sessions() as session:
            return to_response(session, [session.get_one(Query, query.id)])[0]


def _new_query(prepared: PreparedQuery, timings_ms: dict[str, float]) -> Query:
    retrieval = prepared.config.retrieval
    return Query(
        id=uuid.uuid4(),
        knowledge_base_id=prepared.request.knowledge_base_id,
        conversation_id=prepared.request.conversation_id,
        question=prepared.request.question,
        mode=retrieval.mode.value,
        top_k=retrieval.top_k,
        reranked=prepared.config.rerank,
        timings_ms=timings_ms,
        latency_ms=sum(timings_ms.values()),
    )


def _history(session: Session, conversation_id: uuid.UUID) -> list[ChatMessage]:
    latest = session.scalars(
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.id.desc())
        .limit(_HISTORY)
    ).all()
    return [
        ChatMessage("user" if message.role == "user" else "assistant", message.content)
        for message in reversed(latest)
    ]


def _append_messages(session: Session, query: Query) -> None:
    conversation = session.get_one(Conversation, query.conversation_id)
    conversation.title = conversation.title or query.question[:200]
    conversation.updated_at = func.now()
    for role, content, query_id in (
        ("user", query.question, None),
        ("assistant", query.answer or "", query.id),
    ):
        session.add(
            Message(conversation_id=conversation.id, role=role, content=content, query_id=query_id)
        )
        session.flush()  # one by one, so that IDs follow the order of the messages


def _retrieval_logs(
    session: Session,
    query_id: uuid.UUID,
    prepared: PreparedQuery,
    trace: SearchTrace,
    context: BuiltContext | None,
) -> list[RetrievalLog]:
    ids = [uuid.UUID(passage.chunk.chunk_id) for passage in trace.candidates]
    # Locked until the end of the transaction, so that they cannot be deleted before it.
    existing = set(
        session.scalars(
            select(ChunkRow.id)
            .where(ChunkRow.id.in_(ids))
            .order_by(ChunkRow.id)
            .with_for_update(key_share=True, read=True)
        )
    )
    labels = {p.chunk.chunk_id: p.label for p in context.passages} if context else {}
    reasons = {item.chunk_id: item.reason for item in context.excluded} if context else {}
    selected = {passage.chunk.chunk_id for passage in trace.ranked}
    logs = []
    for passage, chunk_id in zip(trace.candidates, ids, strict=True):
        found, chunk = passage.retrieved, passage.chunk
        logs.append(
            RetrievalLog(
                query_id=query_id,
                chunk_id=chunk_id if chunk_id in existing else None,
                source_name=prepared.source_names.get(chunk.document_id, "deleted document"),
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                original_rank=passage.original_rank,
                final_rank=passage.final_rank,
                selected=chunk.chunk_id in selected,
                vector_rank=found.vector_rank,
                vector_score=found.vector_score,
                bm25_rank=found.bm25_rank,
                bm25_score=found.bm25_score,
                rrf_score=found.rrf_score,
                rerank_score=passage.rerank_score,
                term_scores=found.term_scores,
                explanation=found.explanation,
                context_label=labels.get(chunk.chunk_id),
                excluded_reason=reasons.get(chunk.chunk_id),
            )
        )
    return logs


def to_response(session: Session, queries: Sequence[Query]) -> list[QueryResponse]:
    """Add the text of cited passages, where it still exists."""
    ids = {uuid.UUID(citation["chunk_id"]) for query in queries for citation in query.citations}
    texts: dict[Any, str] = {
        chunk_id: text
        for chunk_id, text in session.execute(
            select(ChunkRow.id, ChunkRow.text).where(ChunkRow.id.in_(ids))
        )
    }
    responses = []
    for query in queries:
        citations = [
            CitationResponse(**citation, text=texts.get(uuid.UUID(citation["chunk_id"])))
            for citation in query.citations
        ]
        columns = {c.key: getattr(query, c.key) for c in Query.__table__.columns}
        responses.append(QueryResponse.model_validate(columns | {"citations": citations}))
    return responses


def retrieval_trace(session: Session, query: Query) -> RetrievalResponse:
    """Return how the evidence for a query was found."""
    rows = session.execute(
        select(RetrievalLog, ChunkRow.text)
        .outerjoin(ChunkRow, RetrievalLog.chunk_id == ChunkRow.id)
        .where(RetrievalLog.query_id == query.id)
        .order_by(RetrievalLog.final_rank)
    )
    passages = []
    for log, text in rows:
        columns = {c.key: getattr(log, c.key) for c in RetrievalLog.__table__.columns}
        columns |= {"text": text, "in_context": log.context_label is not None}
        passages.append(PassageResponse.model_validate(columns))
    return RetrievalResponse(
        query_id=query.id,
        question=query.question,
        search_query=query.search_query,
        mode=query.mode,  # type: ignore[arg-type]
        reranked=query.reranked,
        timings_ms=query.timings_ms,
        passages=passages,
    )
