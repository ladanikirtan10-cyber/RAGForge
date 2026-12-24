"""The benchmark engine, on a corpus where the right numbers are known."""

import json

import pytest

from evaluation.benchmarks import Experiment, run_benchmark, standard_experiments
from evaluation.datasets import BenchmarkDataset, DatasetError, load_dataset, parse_dataset
from evaluation.reports import to_dict, to_markdown
from rag_engine.chunking import ChunkingConfig
from rag_engine.pipeline import RAGConfig, RAGPipeline
from rag_engine.retrieval import RetrievalConfig, RetrievalMode, Retriever
from rag_engine.vector_store import NumpyVectorStore
from tests.fakes import WordHashEmbedder
from tests.integration.test_pipeline import OverlapScorer, ScriptedLLM

DATA = {
    "name": "tiny",
    "questions": [
        {
            "id": "oil",
            "question": "arm oil",
            "expected_answer": "Oil it every 500 hours",
            "evidence": [{"document": "guide.txt", "text": "arm needs  oil every\n500 hours"}],
        },
        {
            "id": "both",
            "question": "paint",
            "evidence": [
                {"document": "guide.txt", "text": "Paint the arm blue."},
                {"document": "other.txt", "text": "Paint dries in a day."},
            ],
        },
        {"id": "none", "question": "capital of France", "answerable": False},
    ],
}
BM25 = Experiment("BM25", RAGConfig(RetrievalConfig(RetrievalMode.BM25, top_k=3), rerank=False))


@pytest.fixture
def pipeline(tmp_path):
    embedder = WordHashEmbedder()
    pipeline = RAGPipeline(
        Retriever(embedder, NumpyVectorStore(embedder.dimension, embedder.model_id)),
        embedder,
        OverlapScorer(),
        ScriptedLLM("Oil it every 500 hours [1].", "Blue [1]. A day [2].", "It is Paris."),
    )
    texts = {
        "guide.txt": "Paint the arm blue.\n\nThe arm needs oil every 500 hours.",
        "other.txt": "Paint dries in a day.\n\nMeals cost 45 euros.",
    }
    for name, text in texts.items():
        (tmp_path / name).write_text(text)
        pipeline.index_file(
            tmp_path / name, "kb", document_id=name, chunking=ChunkingConfig(chunk_size=40)
        )
    return pipeline


NAMES = {"guide.txt": "guide.txt", "other.txt": "other.txt"}


def test_measures_known_results(pipeline):
    report = run_benchmark(pipeline, "kb", parse_dataset(DATA), [BM25], NAMES, k_values=[1, 3])
    [result] = report.results
    questions = {q.question_id: q for q in result.questions}

    # "arm oil" matches both guide passages, the one with both words first.
    assert questions["oil"].metrics["recall@1"] == 1
    assert questions["oil"].metrics["precision@3"] == pytest.approx(1 / 3)
    # Two passages hold the word "paint", one for each piece of evidence.
    assert questions["both"].metrics["recall@1"] == 1 / 2
    assert questions["both"].metrics["recall@3"] == 1
    assert "none" not in questions
    assert result.metrics["mrr"] == 1
    assert result.metrics["recall@1"] == pytest.approx(3 / 4)
    assert result.latency.mean_ms > 0
    assert result.question_count == 2


def test_evidence_split_over_chunks_or_reformatted_is_still_found(pipeline, tmp_path):
    path = tmp_path / "split.txt"
    path.write_text("Valves must close slowly to avoid pressure shocks in the pipe system.")
    pipeline.index_file(path, "kb", document_id="split.txt", chunking=ChunkingConfig(chunk_size=45))
    data = {
        "name": "x",
        "questions": [
            {
                "id": "v",
                "question": "valves",
                "evidence": [
                    {"document": "split.txt", "text": "valves must close slowly to avoid pressure"}
                ],
            }
        ],
    }
    names = {**NAMES, "split.txt": "split.txt"}
    report = run_benchmark(pipeline, "kb", parse_dataset(data), [BM25], names, k_values=[1])
    assert report.results[0].metrics["recall@1"] == 1


def test_labels_may_name_documents_or_chunks(pipeline):
    chunk = next(c for c in pipeline.retriever.chunks("kb") if "Meals" in c.text)
    data = {
        "name": "x",
        "questions": [
            {"id": "doc", "question": "meals", "relevant_documents": ["other.txt"]},
            {"id": "chunk", "question": "meals", "relevant_chunk_ids": [chunk.chunk_id]},
        ],
    }
    report = run_benchmark(pipeline, "kb", parse_dataset(data), [BM25], NAMES, k_values=[1])
    assert [q.metrics["recall@1"] for q in report.results[0].questions] == [1, 1]


def test_answer_quality_is_measured_only_on_request(pipeline):
    dataset = parse_dataset(DATA)
    plain = run_benchmark(pipeline, "kb", dataset, [BM25], NAMES, k_values=[3])
    assert "citation_correctness" not in plain.results[0].metrics
    config = Experiment("v", RAGConfig(RetrievalConfig(RetrievalMode.VECTOR, top_k=3), rerank=True))
    [result] = run_benchmark(
        pipeline, "kb", dataset, [config], NAMES, k_values=[3], answers=True
    ).results
    assert 0 <= result.metrics["citation_correctness"] <= 1
    assert result.metrics["refusal_accuracy"] == 1  # refused by the relevance threshold
    assert result.metrics["false_refusal_rate"] == 0
    assert result.questions[0].answer == "Oil it every 500 hours [1]."


def test_evidence_that_is_not_in_the_documents_is_an_error(pipeline):
    for evidence in (
        {"document": "guide.txt", "text": "never written"},
        {"document": "missing.txt", "text": "x"},
    ):
        data = {"name": "x", "questions": [{"id": "q", "question": "a", "evidence": [evidence]}]}
        with pytest.raises(DatasetError, match="q"):
            run_benchmark(pipeline, "kb", parse_dataset(data), [BM25], NAMES, k_values=[1])


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"name": "x", "questions": []},
        {"name": "x", "questions": [{"id": "a", "question": "q"}]},
        {"name": "x", "questions": [{"id": "a", "question": " ", "answerable": False}]},
        {"name": "x", "questions": [{"id": "a", "question": "q", "answerable": False}] * 2},
        {"name": "x", "questions": [{"id": "a", "question": "q", "evidence": [{"text": "x"}]}]},
        [],
    ],
)
def test_malformed_datasets_are_rejected(data):
    with pytest.raises(DatasetError):
        parse_dataset(data)


def test_bundled_dataset_loads_and_files_that_are_not_json_do_not(tmp_path):
    dataset = load_dataset("northwind")
    assert isinstance(dataset, BenchmarkDataset)
    assert any(not question.answerable for question in dataset.questions)
    (tmp_path / "bad.json").write_text("{")
    with pytest.raises(DatasetError):
        load_dataset(tmp_path / "bad.json")


def test_datasets_survive_a_round_trip():
    dataset = load_dataset("northwind")
    assert parse_dataset(json.loads(json.dumps(dataset.to_dict()))) == dataset


def test_reports_carry_the_measured_values(pipeline):
    report = run_benchmark(pipeline, "kb", parse_dataset(DATA), [BM25], NAMES, k_values=[1])
    data = json.loads(json.dumps(to_dict(report)))
    assert data["experiments"][0]["metrics"]["recall@1"] == pytest.approx(0.75)
    text = to_markdown(report)
    assert "| BM25 |" in text
    assert "0.750" in text
    assert "2 questions" in text


def test_the_standard_experiments_are_the_four_in_the_specification():
    described = [
        (e.config.retrieval.mode.value, e.config.rerank) for e in standard_experiments(top_k=5)
    ]
    assert described == [("vector", False), ("bm25", False), ("hybrid", False), ("hybrid", True)]
