"""Benchmark runs."""

import uuid
from datetime import datetime
from typing import Annotated, Any, Self

from pydantic import Field, model_validator

from backend.app.schemas.common import Request, Response


class EvaluationRequest(Request):
    """A benchmark to run."""

    knowledge_base_id: uuid.UUID
    dataset: str | dict[str, Any]
    """The name of a bundled dataset, or a dataset."""
    k_values: list[Annotated[int, Field(ge=1, le=50)]] = Field(
        default=[1, 3, 5], min_length=1, max_length=5
    )
    answers: bool = False
    """Also write and score answers, which takes far longer."""
    judge: bool = False
    """Also let the language model rate the answers."""

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.judge and not self.answers:
            raise ValueError("Rating answers needs answers to be turned on.")
        return self


class DatasetResponse(Response):
    """A bundled dataset."""

    name: str
    questions: int


class EvaluationResponse(Response):
    """A run."""

    id: uuid.UUID
    knowledge_base_id: uuid.UUID
    dataset_name: str
    settings: dict[str, Any]
    status: str
    error: str | None
    done: int
    total: int
    indexing_ms: float | None
    created_at: datetime
    finished_at: datetime | None


class ExperimentResponse(Response):
    """What one configuration achieved."""

    name: str
    config: dict[str, Any]
    question_count: int
    metrics: dict[str, float]
    latency: dict[str, float]
    questions: list[dict[str, Any]]


class EvaluationDetail(EvaluationResponse):
    """A run with its results."""

    experiments: list[ExperimentResponse]
