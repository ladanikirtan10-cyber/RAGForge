"""Runs benchmarks in the background."""

import logging
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import ColumnElement, func, select, update

from backend.app.core.config import Settings
from backend.app.core.errors import AppError, describe
from backend.app.database.session import Sessions
from backend.app.models import (
    Document,
    DocumentStatus,
    Evaluation,
    EvaluationResult,
    EvaluationStatus,
    User,
)
from backend.app.schemas.evaluation import EvaluationRequest
from backend.app.schemas.query import Preferences
from backend.app.services.access import get_knowledge_base
from backend.app.services.engine import EngineHost
from backend.app.services.indexing import ABANDONED_AFTER
from backend.app.services.queries import rag_config
from evaluation.benchmarks import BenchmarkReport, run_benchmark, standard_experiments
from evaluation.datasets import DatasetError, bundled_datasets, load_dataset, parse_dataset
from evaluation.metrics import AnswerJudge
from evaluation.reports import to_dict, to_markdown

logger = logging.getLogger(__name__)

_MAX_QUESTIONS = 1000
_PROGRESS_SECONDS = 0.5


class EvaluationService:
    """Runs one benchmark at a time, since two would distort each other's timings."""

    def __init__(self, settings: Settings, sessions: Sessions, host: EngineHost) -> None:
        self._settings = settings
        self._sessions = sessions
        self._host = host
        self._executor = ThreadPoolExecutor(1, "evaluation")

    def resume(self) -> None:
        """Mark runs that a restart cut off. Their partial timings would be of no use."""
        cut_off: list[ColumnElement[bool]] = [
            Evaluation.status.in_([EvaluationStatus.QUEUED, EvaluationStatus.RUNNING])
        ]
        if self._settings.stateless:  # other servers may still be at work
            cut_off.append(Evaluation.updated_at < func.now() - ABANDONED_AFTER)
        with self._sessions.begin() as session:
            session.execute(
                update(Evaluation)
                .where(*cut_off)
                .values(
                    status=EvaluationStatus.FAILED,
                    error="The run was cut off by a restart of the server.",
                )
            )

    def start(self, user: User, request: EvaluationRequest) -> Evaluation:
        """Check the dataset and queue a run."""
        data = _read_dataset(request.dataset)
        evaluation = Evaluation(
            id=uuid.uuid4(),
            knowledge_base_id=request.knowledge_base_id,
            dataset_name=data["name"],
            dataset=data,
            settings={
                "k_values": sorted(set(request.k_values)),
                "answers": request.answers,
                "judge": request.judge,
                "preferences": Preferences(**user.preferences).model_dump(mode="json"),
            },
            status=EvaluationStatus.QUEUED,
        )
        with self._sessions.begin() as session:
            get_knowledge_base(session, user, request.knowledge_base_id)
            session.add(evaluation)
        if self._settings.stateless:  # the server may stop once it has answered
            self._run(evaluation.id)
        else:
            self._executor.submit(self._run, evaluation.id)
        return evaluation

    def close(self) -> None:
        """Stop after the current run."""
        self._executor.shutdown(cancel_futures=True)

    def _run(self, evaluation_id: uuid.UUID) -> None:
        try:
            with self._sessions.begin() as session:
                evaluation = session.get(Evaluation, evaluation_id)
                if evaluation is None:
                    return
                evaluation.status = EvaluationStatus.RUNNING
            try:
                report = self._measure(evaluation)
            except DatasetError as error:
                self._fail(evaluation_id, str(error))
            except Exception as error:
                self._fail(evaluation_id, describe(error).message)
            else:
                self._store(evaluation_id, report)
        except Exception:
            logger.exception("evaluation_aborted", extra={"evaluation_id": evaluation_id})

    def _measure(self, evaluation: Evaluation) -> BenchmarkReport:
        settings = evaluation.settings
        preferences = Preferences(**settings["preferences"])
        engine = self._host.get(timeout=None)
        engine.refresh(evaluation.knowledge_base_id)
        pipeline, _ = engine.pipeline(preferences.model)
        indexed = (
            Document.knowledge_base_id == evaluation.knowledge_base_id,
            Document.status == DocumentStatus.INDEXED,
        )
        with self._sessions() as session:
            rows = session.execute(select(Document.id, Document.filename).where(*indexed))
            names = {str(document_id): name for document_id, name in rows}
            indexing_ms = session.scalar(select(func.sum(Document.indexing_ms)).where(*indexed))
        last_update = 0.0

        def on_progress(done: int, total: int) -> None:
            nonlocal last_update
            if done < total and time.monotonic() - last_update < _PROGRESS_SECONDS:
                return
            last_update = time.monotonic()
            with self._sessions.begin() as session:
                session.execute(
                    update(Evaluation)
                    .where(Evaluation.id == evaluation.id)
                    .values(done=done, total=total)
                )

        judge = AnswerJudge(engine.make_llm(preferences.model)) if settings["judge"] else None
        return run_benchmark(
            pipeline,
            str(evaluation.knowledge_base_id),
            parse_dataset(evaluation.dataset),
            standard_experiments(preferences.top_k, rag_config(preferences, self._settings)),
            names,
            k_values=settings["k_values"],
            answers=settings["answers"],
            judge=judge,
            indexing_ms=indexing_ms,
            on_progress=on_progress,
        )

    def _store(self, evaluation_id: uuid.UUID, report: BenchmarkReport) -> None:
        with self._sessions.begin() as session:
            evaluation = session.get(Evaluation, evaluation_id, with_for_update=True)
            if evaluation is None:
                return
            evaluation.status = EvaluationStatus.COMPLETED
            evaluation.indexing_ms = report.indexing_ms
            evaluation.report = to_markdown(report)
            evaluation.finished_at = datetime.now(UTC)
            session.add_all(
                EvaluationResult(evaluation_id=evaluation_id, position=position, **experiment)
                for position, experiment in enumerate(to_dict(report)["experiments"])
            )

    def _fail(self, evaluation_id: uuid.UUID, reason: str) -> None:
        logger.warning("evaluation_failed", extra={"evaluation_id": evaluation_id})
        with self._sessions.begin() as session:
            session.execute(
                update(Evaluation)
                .where(Evaluation.id == evaluation_id)
                .values(status=EvaluationStatus.FAILED, error=reason, finished_at=datetime.now(UTC))
            )


def _read_dataset(source: str | dict[str, Any]) -> dict[str, Any]:
    """Return a valid dataset as data. Names are looked up among the bundled ones only."""
    try:
        if isinstance(source, str):
            if source not in bundled_datasets():
                raise DatasetError(f"There is no dataset named {source!r}.")
            dataset = load_dataset(source)
        else:
            dataset = parse_dataset(source)
    except DatasetError as error:
        raise AppError(422, "invalid_request", str(error)) from error
    if len(dataset.questions) > _MAX_QUESTIONS:
        raise AppError(
            422, "invalid_request", f"A dataset can have {_MAX_QUESTIONS} questions at most."
        )
    return dataset.to_dict()
