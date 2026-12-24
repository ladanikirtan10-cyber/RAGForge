"""The benchmark engine."""

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime

from evaluation.benchmarks.relevance import Covers, RelevanceLabels
from evaluation.datasets import BenchmarkDataset, BenchmarkQuestion
from evaluation.metrics import (
    AnswerJudge,
    LatencySummary,
    citation_correctness,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    summarize_latency,
)
from rag_engine.pipeline import AnswerStatus, RAGConfig, RAGPipeline
from rag_engine.retrieval import RetrievalConfig, RetrievalMode


@dataclass(frozen=True, slots=True)
class Experiment:
    """A named configuration to measure."""

    name: str
    config: RAGConfig


@dataclass(frozen=True, slots=True)
class QuestionResult:
    """What one experiment did with one question. Metrics that do not apply are absent."""

    question_id: str
    question: str
    answerable: bool
    metrics: dict[str, float]
    latency_ms: float
    retrieved_chunk_ids: list[str]
    answer: str | None = None


@dataclass(frozen=True, slots=True)
class ExperimentResult:
    """Averages of one experiment, and the questions behind them.

    ``question_count`` counts answerable questions: only those have retrieval metrics.
    """

    experiment: Experiment
    question_count: int
    metrics: dict[str, float]
    latency: LatencySummary
    questions: list[QuestionResult]


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    """A finished benchmark."""

    dataset: str
    created_at: datetime
    k_values: list[int]
    results: list[ExperimentResult]
    indexing_ms: float | None = None


def standard_experiments(top_k: int = 5, base: RAGConfig | None = None) -> list[Experiment]:
    """Return the four configurations the project compares.

    Args:
        top_k: Passages returned by each.
        base: Every other setting.
    """
    base = base or RAGConfig()

    def experiment(name: str, mode: RetrievalMode, *, rerank: bool) -> Experiment:
        retrieval = replace(
            base.retrieval,
            mode=mode,
            top_k=top_k,
            candidate_k=max(top_k, base.retrieval.candidate_k),
        )
        return Experiment(name, replace(base, retrieval=retrieval, rerank=rerank))

    return [
        experiment("Vector", RetrievalMode.VECTOR, rerank=False),
        experiment("BM25", RetrievalMode.BM25, rerank=False),
        experiment("Hybrid", RetrievalMode.HYBRID, rerank=False),
        experiment("Hybrid + reranking", RetrievalMode.HYBRID, rerank=True),
    ]


def run_benchmark(
    pipeline: RAGPipeline,
    knowledge_base_id: str,
    dataset: BenchmarkDataset,
    experiments: Sequence[Experiment],
    source_names: Mapping[str, str],
    *,
    k_values: Sequence[int] = (1, 3, 5, 10),
    answers: bool = False,
    judge: AnswerJudge | None = None,
    indexing_ms: float | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> BenchmarkReport:
    """Measure every experiment on every question.

    Retrieval is measured to the largest of ``k_values``, whatever ``top_k`` an experiment has.
    Answers, if requested, are generated with the experiment's own settings.

    Args:
        pipeline: Holds the indexed documents.
        knowledge_base_id: The knowledge base to search.
        dataset: The questions.
        experiments: The configurations to compare.
        source_names: Document names by ID.
        k_values: Cut-offs for the ranking metrics.
        answers: Also generate answers and score them. Much slower.
        judge: Adds the scores that need a language model. Only used with ``answers``.
        indexing_ms: How long indexing took, if known. Only recorded.
        on_progress: Called with the number of finished and of all questions.

    Raises:
        DatasetError: If a label does not match the indexed documents.
    """
    depths = sorted(set(k_values))
    labels = RelevanceLabels(pipeline.retriever.chunks(knowledge_base_id), source_names)
    # Checked for all questions first, so that a bad label does not surface after minutes of work.
    known = {q.question_id: labels.for_question(q) for q in dataset.questions if q.answerable}
    questions = [q for q in dataset.questions if q.answerable or answers]
    results = []
    done = 0
    for experiment in experiments:
        config = _at_depth(experiment.config, depths[-1])
        # The first query loads models and fills caches. It must not count.
        pipeline.search(dataset.questions[0].question, knowledge_base_id, config)
        measured = []
        for question in questions:
            trace = pipeline.search(question.question, knowledge_base_id, config)
            ranked = [passage.chunk for passage in trace.ranked]
            metrics: dict[str, float] = {}
            if question.answerable:
                covers, count = known[question.question_id]
                metrics = _ranking_metrics([covers(chunk) for chunk in ranked], count, depths)
            text = None
            if answers:
                text, scores = _measure_answer(
                    pipeline,
                    knowledge_base_id,
                    question,
                    experiment.config,
                    source_names,
                    known[question.question_id][0] if question.answerable else None,
                    judge,
                )
                metrics |= scores
            measured.append(
                QuestionResult(
                    question_id=question.question_id,
                    question=question.question,
                    answerable=question.answerable,
                    metrics=metrics,
                    latency_ms=sum(trace.timings_ms.values()),
                    retrieved_chunk_ids=[chunk.chunk_id for chunk in ranked],
                    answer=text,
                )
            )
            done += 1
            if on_progress:
                on_progress(done, len(questions) * len(experiments))
        results.append(
            ExperimentResult(
                experiment=experiment,
                question_count=len(known),
                metrics=_average(measured),
                latency=summarize_latency([result.latency_ms for result in measured]),
                questions=measured,
            )
        )
    return BenchmarkReport(dataset.name, datetime.now(UTC), depths, results, indexing_ms)


def _at_depth(config: RAGConfig, depth: int) -> RAGConfig:
    retrieval: RetrievalConfig = replace(
        config.retrieval, top_k=depth, candidate_k=max(depth, config.retrieval.candidate_k)
    )
    return replace(config, retrieval=retrieval)


def _ranking_metrics(
    ranking: list[set[str]], relevant_count: int, depths: list[int]
) -> dict[str, float]:
    metrics = {"mrr": reciprocal_rank(ranking)}
    for k in depths:
        metrics[f"precision@{k}"] = precision_at_k(ranking, k)
        metrics[f"recall@{k}"] = recall_at_k(ranking, relevant_count, k)
        metrics[f"ndcg@{k}"] = ndcg_at_k(ranking, relevant_count, k)
    return metrics


def _measure_answer(
    pipeline: RAGPipeline,
    knowledge_base_id: str,
    question: BenchmarkQuestion,
    config: RAGConfig,
    source_names: Mapping[str, str],
    covers: Covers | None,
    judge: AnswerJudge | None,
) -> tuple[str, dict[str, float]]:
    answer = pipeline.answer(
        question.question, knowledge_base_id, config, source_names=source_names
    )
    refused = answer.status is AnswerStatus.INSUFFICIENT_EVIDENCE
    if covers is None:
        return answer.text, {"refusal_accuracy": float(refused)}
    scores: dict[str, float | None] = {"false_refusal_rate": float(refused)}
    if not refused:
        by_label = {passage.label: passage.chunk for passage in answer.context.passages}
        cited = [covers(by_label[citation.label]) for citation in answer.citations]
        scores["citation_correctness"] = citation_correctness(cited)
        if judge:
            passages = [chunk.text for chunk in by_label.values()]
            scores["faithfulness"] = judge.faithfulness(answer.text, passages)
            scores["answer_relevance"] = judge.answer_relevance(question.question, answer.text)
            scores["context_relevance"] = judge.context_relevance(question.question, passages)
            if question.expected_answer:
                scores["answer_correctness"] = judge.answer_correctness(
                    question.question, answer.text, question.expected_answer
                )
    return answer.text, {name: score for name, score in scores.items() if score is not None}


def _average(questions: list[QuestionResult]) -> dict[str, float]:
    """Average each metric over the questions it applies to."""
    values: dict[str, list[float]] = defaultdict(list)
    for question in questions:
        for name, value in question.metrics.items():
            values[name].append(value)
    return {name: sum(numbers) / len(numbers) for name, numbers in values.items()}
