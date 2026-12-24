"""Benchmark runs."""

import uuid
from datetime import datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.models.base import Base, Identified, Timestamped, owned_by


class EvaluationStatus(StrEnum):
    """The state of a run."""

    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class Evaluation(Identified, Timestamped, Base):
    """A benchmark run on one knowledge base. The dataset is kept, so a run can be explained."""

    __tablename__ = "evaluations"

    knowledge_base_id: Mapped[uuid.UUID] = owned_by("knowledge_bases.id")
    dataset_name: Mapped[str] = mapped_column(String(200))
    dataset: Mapped[dict[str, Any]]
    settings: Mapped[dict[str, Any]]
    status: Mapped[str] = mapped_column(String(20), default=EvaluationStatus.QUEUED.value)
    error: Mapped[str | None] = mapped_column(Text)
    done: Mapped[int] = mapped_column(default=0)
    total: Mapped[int] = mapped_column(default=0)
    indexing_ms: Mapped[float | None]
    report: Mapped[str | None] = mapped_column(Text)
    finished_at: Mapped[datetime | None]


class EvaluationResult(Identified, Base):
    """What one experiment of a run measured."""

    __tablename__ = "evaluation_results"
    __table_args__ = (UniqueConstraint("evaluation_id", "name"),)

    evaluation_id: Mapped[uuid.UUID] = owned_by("evaluations.id")
    position: Mapped[int]
    name: Mapped[str] = mapped_column(String(100))
    config: Mapped[dict[str, Any]]
    question_count: Mapped[int]
    metrics: Mapped[dict[str, Any]]
    latency: Mapped[dict[str, Any]]
    questions: Mapped[list[Any]]
