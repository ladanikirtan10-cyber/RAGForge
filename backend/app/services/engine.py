"""Owns the RAG engine: its models, its indexes and their files."""

import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

from sqlalchemy import select

from backend.app.core.config import Settings
from backend.app.core.errors import AppError
from backend.app.database.session import Sessions
from backend.app.models import ChunkRow, Document, DocumentStatus
from rag_engine.chunking import Chunk, ChunkingStrategy
from rag_engine.embeddings import Embedder, EmbeddingEngine
from rag_engine.generation import LanguageModel, OllamaModel, OpenAICompatibleModel
from rag_engine.ingestion import DocumentIngestor
from rag_engine.pipeline import RAGPipeline
from rag_engine.reranking import CrossEncoderScorer, PassageScorer
from rag_engine.retrieval import Retriever

logger = logging.getLogger(__name__)

_RETRY_AFTER = 30.0


class ListingModel(LanguageModel, Protocol):
    """A language model whose server can say which models it has."""

    def list_models(self) -> list[str]:
        """Return the names of the available models."""


@dataclass(frozen=True)
class EngineModels:
    """The pretrained models. ``make_llm`` takes a model name, or None for the configured one."""

    embedder: Embedder
    scorer: PassageScorer
    make_llm: Callable[[str | None], ListingModel]


def load_models(settings: Settings) -> EngineModels:
    """Return the models named in the settings. They load on first use."""

    @lru_cache(maxsize=16)
    def make_llm(name: str | None) -> ListingModel:
        if settings.llm_provider == "ollama":
            return OllamaModel(name or settings.llm_model, settings.llm_base_url)
        if name and name != settings.llm_model:
            # Hosted models cost money, so the operator decides which one is used.
            raise AppError(422, "invalid_request", "The model is fixed by the server.")
        key = settings.llm_api_key.get_secret_value() if settings.llm_api_key else None
        return OpenAICompatibleModel(settings.llm_model, settings.llm_base_url, api_key=key)

    return EngineModels(
        EmbeddingEngine(settings.embedding_model),
        CrossEncoderScorer(settings.reranker_model),
        make_llm,
    )


class LoadedEngine:
    """The engine, ready for use."""

    def __init__(self, settings: Settings, models: EngineModels, retriever: Retriever) -> None:
        self._settings = settings
        self._models = models
        self._saving = threading.Lock()
        self.retriever = retriever
        self.embedder = models.embedder
        self.make_llm = models.make_llm
        self.ingestor = DocumentIngestor(settings.ingestion)

    def pipeline(self, model: str | None = None) -> tuple[RAGPipeline, str]:
        """Return a pipeline that answers with ``model``, and the name of that model."""
        llm = self.make_llm(model)
        pipeline = RAGPipeline(
            self.retriever, self.embedder, self._models.scorer, llm, self.ingestor
        )
        return pipeline, llm.name

    def save(self) -> None:
        """Write the vectors to disk."""
        with self._saving:
            self.retriever.save(self._settings.index_path)


class EngineHost:
    """Loads the engine in the background, so that the API can start and report on it."""

    def __init__(
        self,
        settings: Settings,
        sessions: Sessions,
        loader: Callable[[Settings], EngineModels],
    ) -> None:
        self._settings = settings
        self._sessions = sessions
        self._loader = loader
        self._executor = ThreadPoolExecutor(1, "engine")
        self._lock = threading.Lock()
        self._loading: Future[LoadedEngine] = self._executor.submit(self._load)
        self._failed_at: float | None = None

    @property
    def status(self) -> str:
        """``loading``, ``ready`` or ``failed``."""
        if not self._loading.done():
            return "loading"
        return "failed" if self._loading.exception() else "ready"

    def get(self, timeout: float | None = 60) -> LoadedEngine:
        """Return the engine, waiting for it if it is still loading.

        Raises:
            AppError: If it cannot be loaded or is not ready in time.
        """
        with self._lock:
            failed = self._failed_at
            if failed is not None and time.monotonic() - failed > _RETRY_AFTER:
                self._failed_at = None
                self._loading = self._executor.submit(self._load)
            loading = self._loading
        try:
            return loading.result(timeout)
        except FutureTimeoutError as error:
            message = "The models are still loading. Try again in a minute."
            raise AppError(503, "engine_unavailable", message) from error
        except Exception as error:
            raise AppError(503, "engine_unavailable", f"The engine is down: {error}") from error

    def get_if_ready(self) -> LoadedEngine | None:
        """Return the engine, or None if it is loading or failed."""
        return self._loading.result() if self.status == "ready" else None

    def close(self) -> None:
        """Stop loading."""
        self._executor.shutdown(cancel_futures=True)

    def _load(self) -> LoadedEngine:
        started = time.perf_counter()
        try:
            models = self._loader(self._settings)
            chunks = self._stored_chunks()
            retriever = Retriever.restore(
                models.embedder,
                self._settings.index_path,
                chunks,
                bm25_k1=self._settings.bm25_k1,
                bm25_b=self._settings.bm25_b,
            )
            engine = LoadedEngine(self._settings, models, retriever)
            engine.save()
        except Exception:
            self._failed_at = time.monotonic()
            logger.exception("engine_failed")
            raise
        seconds = round(time.perf_counter() - started, 2)
        logger.info("engine_ready", extra={"chunks": len(chunks), "seconds": seconds})
        return engine

    def _stored_chunks(self) -> list[Chunk]:
        """Return the chunks of all indexed documents. The rest will be indexed again."""
        query = (
            select(ChunkRow)
            .join(Document, ChunkRow.document_id == Document.id)
            .where(Document.status == DocumentStatus.INDEXED)
        )
        with self._sessions() as session:
            return [
                Chunk(
                    chunk_id=str(row.id),
                    document_id=str(row.document_id),
                    knowledge_base_id=str(row.knowledge_base_id),
                    index=row.chunk_index,
                    text=row.text,
                    char_start=row.char_start,
                    char_end=row.char_end,
                    page_start=row.page_start,
                    page_end=row.page_end,
                    strategy=ChunkingStrategy(row.strategy),
                    created_at=row.created_at,
                )
                for row in session.scalars(query)
            ]
