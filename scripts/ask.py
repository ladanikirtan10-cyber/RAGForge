"""Index documents in memory and answer questions about them with a local model.

Needs a running Ollama server. Nothing is stored.

Examples:
    python scripts/ask.py samples "How often does the NR-7 need lubrication?"
    python scripts/ask.py report.pdf "Who approved the budget?" --model llama3.2 --mode bm25
"""

import argparse
import logging
import os
import sys
from pathlib import Path

from rag_engine.embeddings import DEFAULT_MODEL, EmbeddingEngine, EmbeddingError
from rag_engine.generation import LLMError, OllamaModel
from rag_engine.ingestion import DocumentFormat, DocumentIngestor, IngestionError
from rag_engine.pipeline import RAGAnswer, RAGConfig, RAGPipeline
from rag_engine.reranking import CrossEncoderScorer, RerankingError
from rag_engine.retrieval import RetrievalConfig, RetrievalMode, Retriever
from rag_engine.vector_store import NumpyVectorStore


def main() -> int:
    """Run the command. Returns 0 on success and 1 if a model fails."""
    parser = argparse.ArgumentParser(description="Ask questions about local documents.")
    parser.add_argument("path", type=Path, help="a document, or a folder of them")
    parser.add_argument("questions", nargs="+", metavar="question")
    parser.add_argument("--model", default=os.environ.get("RAGFORGE_LLM_MODEL", "qwen2.5:3b"))
    parser.add_argument(
        "--ollama-url", default=os.environ.get("RAGFORGE_LLM_BASE_URL", "http://localhost:11434")
    )
    parser.add_argument("--mode", choices=list(RetrievalMode), default=RetrievalMode.HYBRID)
    parser.add_argument("--no-rerank", action="store_true")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.ERROR)

    config = RAGConfig(
        retrieval=RetrievalConfig(mode=RetrievalMode(arguments.mode)),
        rerank=not arguments.no_rerank,
    )
    embedder = EmbeddingEngine(DEFAULT_MODEL)
    hashes: dict[str, str] = {}
    try:
        pipeline = RAGPipeline(
            Retriever(embedder, NumpyVectorStore(embedder.dimension, embedder.model_id)),
            embedder,
            CrossEncoderScorer(),
            OllamaModel(arguments.model, arguments.ollama_url),
            DocumentIngestor(find_duplicate=hashes.get),
        )
        names = _index(pipeline, arguments.path, hashes)
        for question in arguments.questions:
            print(f"\nQ: {question}")
            _print(pipeline.answer(question, "local", config, source_names=names))
    except (EmbeddingError, RerankingError, LLMError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


def _index(pipeline: RAGPipeline, path: Path, hashes: dict[str, str]) -> dict[str, str]:
    """Index every supported file and return document names by ID."""
    extensions = {f".{document_format}" for document_format in DocumentFormat}
    files = sorted(path.rglob("*")) if path.is_dir() else [path]
    names: dict[str, str] = {}
    for file in files:
        if path.is_dir() and file.suffix.lower() not in extensions:
            continue
        try:
            indexed = pipeline.index_file(file, "local")
        except IngestionError as error:
            print(f"skipped {file.name}: {error}")
            continue
        names[indexed.document.document_id] = file.name
        hashes[indexed.document.sha256] = indexed.document.document_id
        print(f"indexed {file.name}: {len(indexed.chunks)} chunks")
    return names


def _print(answer: RAGAnswer) -> None:
    print(f"A: {answer.text}")
    for citation in answer.citations:
        page = f", page {citation.page_start}" if citation.page_start else ""
        print(f"   [{citation.label}] {citation.source_name}{page}")
    if answer.invalid_labels:
        print(f"   removed invented citations: {answer.invalid_labels}")
    timings = ", ".join(f"{stage} {ms:.0f} ms" for stage, ms in answer.timings_ms.items())
    print(f"   {answer.status} | {timings}")


if __name__ == "__main__":
    sys.exit(main())
