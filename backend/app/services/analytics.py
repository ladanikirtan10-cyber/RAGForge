"""Statistics over a user's own data. Everything is counted when asked for."""

from typing import Any

from sqlalchemy import Float, Select, cast, func, select, true
from sqlalchemy.orm import Session

from backend.app.models import (
    ChunkRow,
    Document,
    DocumentStatus,
    Evaluation,
    KnowledgeBase,
    Query,
    User,
)
from backend.app.schemas.insights import (
    Activity,
    DayUsage,
    ModeUsage,
    OverviewResponse,
    PerformanceAnalytics,
    RetrievalAnalytics,
)

_RECENT = 10


def overview(session: Session, user: User) -> OverviewResponse:
    """Return totals and the latest events."""
    by_status = _counts(session, user, Document, Document.status)
    usage = _counts(session, user, Query, Query.mode)
    return OverviewResponse(
        knowledge_bases=_count(
            session,
            select(func.count()).select_from(KnowledgeBase).where(KnowledgeBase.user_id == user.id),
        ),
        documents=sum(by_status.values()),
        chunks=_count(session, _owned(user, ChunkRow, func.count())),
        queries=sum(usage.values()),
        average_latency_ms=session.scalar(_owned(user, Query, func.avg(Query.latency_ms))),
        documents_by_status=by_status,
        strategy_usage=usage,
        recent_activity=_recent(session, user),
    )


def retrieval(session: Session, user: User) -> RetrievalAnalytics:
    """Return how searches were made and how they ended."""
    count, latency = func.count(), func.avg(Query.latency_ms)
    modes = session.execute(
        _owned(user, Query, Query.mode, count, latency).group_by(Query.mode).order_by(count.desc())
    )
    day = func.date(Query.created_at)
    days = session.execute(
        _owned(user, Query, day, count, latency)
        .where(Query.created_at > func.now() - func.make_interval(0, 0, 0, 30))
        .group_by(day)
        .order_by(day)
    )
    return RetrievalAnalytics(
        modes=[
            ModeUsage(mode=mode, queries=queries, average_latency_ms=average)
            for mode, queries, average in modes
        ],
        reranked_queries=_count(session, _owned(user, Query, count).where(Query.reranked)),
        answer_status=_counts(session, user, Query, Query.status),
        queries_per_day=[
            DayUsage(day=date, queries=queries, average_latency_ms=average)
            for date, queries, average in days
        ],
    )


def performance(session: Session, user: User) -> PerformanceAnalytics:
    """Return latencies, in total and by stage."""
    average, p50, p95 = session.execute(
        _owned(
            user,
            Query,
            func.avg(Query.latency_ms),
            func.percentile_cont(0.5).within_group(Query.latency_ms),
            func.percentile_cont(0.95).within_group(Query.latency_ms),
        )
    ).one()
    stage = func.jsonb_each_text(Query.timings_ms).table_valued("key", "value").lateral()
    stages = session.execute(
        _owned(user, Query, stage.c.key, func.avg(cast(stage.c.value, Float)))
        .join(stage, onclause=true())
        .group_by(stage.c.key)
    )
    indexing = _owned(user, Document, func.avg(Document.indexing_ms)).where(
        Document.status == DocumentStatus.INDEXED
    )
    return PerformanceAnalytics(
        average_latency_ms=average,
        p50_latency_ms=p50,
        p95_latency_ms=p95,
        stages={name: milliseconds for name, milliseconds in stages},
        average_indexing_ms=session.scalar(indexing),
    )


def _owned(user: User, table: Any, *columns: Any) -> Select[*tuple[Any, ...]]:  # noqa: ANN401
    """Select from a table that has a ``knowledge_base_id``, limited to the user's rows."""
    return (
        select(*columns)
        .select_from(table)
        .join(KnowledgeBase, table.knowledge_base_id == KnowledgeBase.id)
        .where(KnowledgeBase.user_id == user.id)
    )


def _count(session: Session, query: Select[*tuple[Any, ...]]) -> int:
    return int(session.scalar(query) or 0)


def _counts(session: Session, user: User, table: Any, column: Any) -> dict[str, int]:  # noqa: ANN401
    rows = session.execute(_owned(user, table, column, func.count()).group_by(column))
    return {value: count for value, count in rows}


def _recent(session: Session, user: User) -> list[Activity]:
    found: list[Activity] = []
    for kind, table, title in (
        ("document", Document, Document.filename),
        ("query", Query, Query.question),
        ("evaluation", Evaluation, Evaluation.dataset_name),
    ):
        rows = session.execute(
            _owned(user, table, table.id, title, table.status, table.created_at)
            .order_by(table.created_at.desc())
            .limit(_RECENT)
        )
        found += [
            Activity(kind=kind, id=item_id, title=text, status=status, at=at)
            for item_id, text, status, at in rows
        ]
    return sorted(found, key=lambda activity: activity.at, reverse=True)[:_RECENT]
