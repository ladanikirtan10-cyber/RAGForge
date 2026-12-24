r"""Compare vector, BM25, hybrid and reranked retrieval on a folder of documents.

Examples:
    python scripts/benchmark.py samples northwind
    python scripts/benchmark.py samples northwind --answers --judge
    python scripts/benchmark.py storage/benchmarks/scifact/documents \
        storage/benchmarks/scifact/dataset.json --chunk-size 20000
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

from evaluation.benchmarks import run_benchmark, standard_experiments
from evaluation.datasets import DatasetError, bundled_datasets, load_dataset
from evaluation.metrics import AnswerJudge
from evaluation.reports import to_dict, to_markdown
from rag_engine.chunking import ChunkingConfig, ChunkingStrategy
from rag_engine.embeddings import DEFAULT_MODEL, EmbeddingEngine, EmbeddingError
from rag_engine.generation import LLMError, OllamaModel
from rag_engine.ingestion import DocumentFormat, DocumentIngestor, IngestionError
from rag_engine.pipeline import RAGPipeline
from rag_engine.reranking import CrossEncoderScorer, RerankingError
from rag_engine.retrieval import Retriever
from rag_engine.vector_store import NumpyVectorStore

REPORTS = Path(__file__).resolve().parents[1] / "evaluation" / "reports"


def main() -> int:
    """Run the command. Returns 0 on success and 1 on failure."""
    arguments = _parse()
    logging.basicConfig(level=logging.ERROR)
    chunking = ChunkingConfig(
        ChunkingStrategy(arguments.strategy), arguments.chunk_size, arguments.overlap
    )
    embedder = EmbeddingEngine(arguments.embedding_model)
    llm = OllamaModel(arguments.model, arguments.ollama_url)
    try:
        dataset = load_dataset(arguments.dataset)
        retriever = Retriever(embedder, NumpyVectorStore(embedder.dimension, embedder.model_id))
        pipeline = RAGPipeline(retriever, embedder, CrossEncoderScorer(), llm)
        names, indexing_ms = _index(pipeline, arguments.documents, chunking)
        report = run_benchmark(
            pipeline,
            "benchmark",
            dataset,
            standard_experiments(top_k=arguments.top_k),
            names,
            answers=arguments.answers,
            judge=AnswerJudge(llm) if arguments.judge else None,
            indexing_ms=indexing_ms,
            on_progress=lambda done, total: print(
                f"\r{done}/{total} questions", end="", file=sys.stderr
            ),
        )
    except (DatasetError, EmbeddingError, RerankingError, LLMError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(file=sys.stderr)
    markdown = to_markdown(report)
    print(markdown)
    target = arguments.output / dataset.name
    target.parent.mkdir(parents=True, exist_ok=True)
    data = to_dict(report) | {
        "chunking": chunking.fingerprint,
        "embedding_model": embedder.model_id,
    }
    target.with_suffix(".md").write_text(markdown, encoding="utf-8")
    target.with_suffix(".json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Saved to {target}.md and {target}.json")
    return 0


def _parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare retrieval methods.")
    parser.add_argument("documents", type=Path, help="folder with the documents")
    parser.add_argument("dataset", help=f"a JSON file, or one of: {', '.join(bundled_datasets())}")
    parser.add_argument("--strategy", choices=list(ChunkingStrategy), default="recursive")
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--overlap", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=5, help="passages used for answers")
    parser.add_argument("--embedding-model", default=DEFAULT_MODEL)
    parser.add_argument("--answers", action="store_true", help="also generate and score answers")
    parser.add_argument("--judge", action="store_true", help="also let the model rate the answers")
    parser.add_argument("--model", default=os.environ.get("RAGFORGE_LLM_MODEL", "qwen2.5:3b"))
    parser.add_argument(
        "--ollama-url", default=os.environ.get("RAGFORGE_LLM_BASE_URL", "http://localhost:11434")
    )
    parser.add_argument("--output", type=Path, default=REPORTS, help="folder for the report")
    return parser.parse_args()


def _index(
    pipeline: RAGPipeline, folder: Path, chunking: ChunkingConfig
) -> tuple[dict[str, str], float]:
    """Index the folder. Returns document names by ID, and the time it took."""
    extensions = {f".{document_format}" for document_format in DocumentFormat}
    ingestor = DocumentIngestor()
    names, chunks, seen = {}, [], set()
    started = time.perf_counter()
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in extensions:
            continue
        try:
            document = ingestor.ingest(path)
        except IngestionError as error:
            print(f"skipped {path.name}: {error}", file=sys.stderr)
            continue
        if document.sha256 in seen:
            print(f"skipped {path.name}: duplicate", file=sys.stderr)
            continue
        seen.add(document.sha256)
        names[document.document_id] = path.name
        chunks += pipeline.chunk(document, "benchmark", chunking).chunks
    pipeline.retriever.index(chunks)
    elapsed = (time.perf_counter() - started) * 1000
    print(f"indexed {len(names)} documents as {len(chunks)} chunks", file=sys.stderr)
    return names, elapsed


if __name__ == "__main__":
    sys.exit(main())
