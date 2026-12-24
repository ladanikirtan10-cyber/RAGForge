"""Benchmarks."""

import re
import uuid
from typing import Literal

from fastapi import APIRouter, Depends, Response
from fastapi.responses import JSONResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.api.deps import ServicesDep, SessionDep, UserDep, limit_expensive
from backend.app.core.errors import AppError
from backend.app.models import Evaluation, EvaluationResult, EvaluationStatus, KnowledgeBase
from backend.app.schemas.common import Limit, Offset, Page
from backend.app.schemas.evaluation import (
    DatasetResponse,
    EvaluationDetail,
    EvaluationRequest,
    EvaluationResponse,
    ExperimentResponse,
)
from backend.app.services.access import get_evaluation
from evaluation.datasets import bundled_datasets, load_dataset

router = APIRouter(prefix="/api/evaluation", tags=["Evaluation"])


@router.get("/datasets")
def list_datasets(_: UserDep) -> list[DatasetResponse]:
    """List the datasets that come with the project."""
    return [
        DatasetResponse(name=name, questions=len(load_dataset(name).questions))
        for name in bundled_datasets()
    ]


@router.post("/run", status_code=202, dependencies=[Depends(limit_expensive)])
def run(
    body: EvaluationRequest, user: UserDep, services: ServicesDep, session: SessionDep
) -> EvaluationResponse:
    """Compare vector, BM25, hybrid and reranked retrieval on a dataset, in the background."""
    evaluation = services.evaluations.start(user, body)
    return EvaluationResponse.model_validate(get_evaluation(session, user, evaluation.id))


@router.get("/results")
def list_results(
    user: UserDep, session: SessionDep, limit: Limit = 20, offset: Offset = 0
) -> Page[EvaluationResponse]:
    """List runs, newest first."""
    query = (
        select(Evaluation)
        .join(KnowledgeBase, Evaluation.knowledge_base_id == KnowledgeBase.id)
        .where(KnowledgeBase.user_id == user.id)
    )
    total = session.scalar(select(func.count()).select_from(query.subquery())) or 0
    rows = session.scalars(
        query.order_by(Evaluation.created_at.desc(), Evaluation.id).limit(limit).offset(offset)
    )
    items = [EvaluationResponse.model_validate(row) for row in rows]
    return Page(items=items, total=total, limit=limit, offset=offset)


@router.get("/results/{evaluation_id}")
def get_result(evaluation_id: uuid.UUID, user: UserDep, session: SessionDep) -> EvaluationDetail:
    """Return a run with its progress or results."""
    return _detail(session, get_evaluation(session, user, evaluation_id))


@router.get(
    "/results/{evaluation_id}/report",
    responses={200: {"content": {"text/markdown": {}, "application/json": {}}}},
)
def download_report(
    evaluation_id: uuid.UUID,
    user: UserDep,
    session: SessionDep,
    format: Literal["markdown", "json"] = "markdown",
) -> Response:
    """Download a finished run as Markdown or JSON."""
    evaluation = get_evaluation(session, user, evaluation_id)
    if evaluation.status != EvaluationStatus.COMPLETED or evaluation.report is None:
        raise AppError(409, "evaluation_not_completed", "The run has no results yet.")
    name = re.sub(r"[^\w-]+", "-", evaluation.dataset_name, flags=re.ASCII).strip("-") or "report"
    suffix = "md" if format == "markdown" else "json"
    headers = {"Content-Disposition": f'attachment; filename="{name}-benchmark.{suffix}"'}
    if format == "markdown":
        return Response(evaluation.report, media_type="text/markdown", headers=headers)
    return JSONResponse(_detail(session, evaluation).model_dump(mode="json"), headers=headers)


def _detail(session: Session, evaluation: Evaluation) -> EvaluationDetail:
    results = session.scalars(
        select(EvaluationResult)
        .where(EvaluationResult.evaluation_id == evaluation.id)
        .order_by(EvaluationResult.position)
    )
    return EvaluationDetail(
        **EvaluationResponse.model_validate(evaluation).model_dump(),
        experiments=[ExperimentResponse.model_validate(result) for result in results],
    )
