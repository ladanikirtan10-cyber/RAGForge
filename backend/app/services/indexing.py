"""Indexes documents in the background."""

import logging
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.errors import AppError, describe
from backend.app.database.session import Sessions
from backend.app.models import ChunkRow, Document, DocumentStatus, EmbeddingRow, KnowledgeBase
from backend.app.services.engine import EngineHost, LoadedEngine
from rag_engine.chunking import ChunkingConfig, ChunkingStrategy
from rag_engine.pipeline import IndexedDocument

logger = logging.getLogger(__name__)

_BUSY = (DocumentStatus.PENDING, DocumentStatus.PROCESSING)


def file_path(settings: Settings, document: Document) -> Path:
    """Return where a document's file is. No part of the path comes from the user."""
    folder = settings.documents_dir / str(document.knowledge_base_id)
    return folder / f"{document.id}.{document.format}"


class IndexingService:
    """Takes documents from ``pending`` to ``indexed`` or ``failed``, one after the other.

    The database is changed last, in one transaction. A crash before that leaves the document in
    ``processing``, and it is indexed again at the next start.
    """

    def __init__(self, settings: Settings, sessions: Sessions, host: EngineHost) -> None:
        self._settings = settings
        self._sessions = sessions
        self._host = host
        self._executor = ThreadPoolExecutor(1, "indexing")

    def resume(self) -> None:
        """Queue what an earlier run left unfinished."""
        with self._sessions.begin() as session:
            session.execute(
                update(Document)
                .where(Document.status == DocumentStatus.PROCESSING)
                .values(status=DocumentStatus.PENDING)
            )
            waiting = session.scalars(
                select(Document.id)
                .where(Document.status == DocumentStatus.PENDING)
                .order_by(Document.created_at)
            ).all()
        for document_id in waiting:
            self.submit(document_id)

    def submit(self, document_id: uuid.UUID) -> None:
        """Queue a document that is ``pending``."""
        self._executor.submit(self._run, document_id)

    def request_reindex(self, session: Session, document_ids: list[uuid.UUID]) -> list[uuid.UUID]:
        """Set documents to ``pending``, except those already waiting or in work.

        Returns the documents to submit once the transaction is committed.
        """
        return list(
            session.scalars(
                update(Document)
                .where(Document.id.in_(document_ids), Document.status.not_in(_BUSY))
                .values(status=DocumentStatus.PENDING, error_code=None, error_message=None)
                .returning(Document.id)
            )
        )

    def forget(self, knowledge_base_id: uuid.UUID, document_id: uuid.UUID | None = None) -> None:
        """Remove a deleted document, or a whole knowledge base, from the indexes."""

        def remove() -> None:
            engine = self._host.get(timeout=None)
            if document_id:
                engine.retriever.remove_document(str(document_id), str(knowledge_base_id))
            else:
                engine.retriever.remove_knowledge_base(str(knowledge_base_id))
            engine.save()

        if self._host.status == "ready":
            remove()
        elif self._host.status == "loading":
            self._executor.submit(remove)
        # If loading failed there is no index. The next one is made from what is left.

    def close(self) -> None:
        """Finish the current document and stop. Waiting ones stay ``pending``."""
        self._executor.shutdown(cancel_futures=True)

    def _run(self, document_id: uuid.UUID) -> None:
        try:
            self._index(document_id)
        except Exception:
            # Typically the database is down. The document is picked up at the next start.
            logger.exception("indexing_aborted", extra={"document_id": document_id})

    def _index(self, document_id: uuid.UUID) -> None:
        with self._sessions.begin() as session:
            document = session.scalar(
                update(Document)
                .where(Document.id == document_id, Document.status == DocumentStatus.PENDING)
                .values(status=DocumentStatus.PROCESSING)
                .returning(Document)
            )
            if document is None:
                return
            knowledge_base = session.get_one(KnowledgeBase, document.knowledge_base_id)
            config = ChunkingConfig(
                ChunkingStrategy(knowledge_base.chunking_strategy),
                knowledge_base.chunk_size,
                knowledge_base.chunk_overlap,
            )
        started = time.perf_counter()
        try:
            engine = self._host.get(timeout=None)
            indexed = engine.pipeline()[0].index_file(
                file_path(self._settings, document),
                str(document.knowledge_base_id),
                document_id=str(document_id),
                filename=document.filename,
                chunking=config,
            )
            engine.save()
        except Exception as error:
            self._record_failure(document, describe(error))
            return
        milliseconds = (time.perf_counter() - started) * 1000
        if self._record_success(document_id, engine, indexed, config, milliseconds):
            logger.info(
                "document_indexed",
                extra={
                    "document_id": document_id,
                    "chunks": len(indexed.chunks),
                    "ms": round(milliseconds),
                },
            )
        else:  # it was deleted in the meantime
            self.forget(document.knowledge_base_id, document_id)

    def _record_success(
        self,
        document_id: uuid.UUID,
        engine: LoadedEngine,
        indexed: IndexedDocument,
        config: ChunkingConfig,
        milliseconds: float,
    ) -> bool:
        with self._sessions.begin() as session:
            row = session.get(Document, document_id, with_for_update=True)
            if row is None:
                return False
            source = indexed.document
            row.index_version += 1
            row.status = DocumentStatus.INDEXED
            row.details = _details(indexed)
            row.warnings = list(source.warnings)
            row.page_count = source.metadata.page_count
            row.word_count = source.word_count
            row.character_count = len(source.text)
            row.chunk_count = len(indexed.chunks)
            row.truncated_chunks = indexed.truncated_chunks
            row.chunking = {
                "strategy": config.strategy.value,
                "chunk_size": config.chunk_size,
                "overlap": config.overlap,
            }
            row.embedding_model = engine.embedder.model_id
            row.indexing_ms = milliseconds
            row.indexed_at = datetime.now(UTC)
            session.execute(delete(ChunkRow).where(ChunkRow.document_id == document_id))
            session.add_all(
                ChunkRow(
                    id=uuid.UUID(chunk.chunk_id),
                    document_id=document_id,
                    knowledge_base_id=row.knowledge_base_id,
                    chunk_index=chunk.index,
                    text=chunk.text,
                    char_start=chunk.char_start,
                    char_end=chunk.char_end,
                    page_start=chunk.page_start,
                    page_end=chunk.page_end,
                    strategy=chunk.strategy.value,
                    created_at=chunk.created_at,
                )
                for chunk in indexed.chunks
            )
            session.flush()
            session.add_all(
                EmbeddingRow(
                    chunk_id=uuid.UUID(chunk.chunk_id),
                    model=engine.embedder.model_id,
                    dimension=engine.embedder.dimension,
                    index_version=row.index_version,
                    created_at=chunk.created_at,
                )
                for chunk in indexed.chunks
            )
        return True

    def _record_failure(self, document: Document, error: AppError) -> None:
        """Store the reason. A failed document is not searchable, not even its old version."""
        logger.warning("indexing_failed", extra={"document_id": document.id, "code": error.code})
        with self._sessions.begin() as session:
            session.execute(delete(ChunkRow).where(ChunkRow.document_id == document.id))
            session.execute(
                update(Document)
                .where(Document.id == document.id)
                .values(
                    status=DocumentStatus.FAILED,
                    error_code=error.code,
                    error_message=error.message,
                    chunk_count=0,
                )
            )
        self.forget(document.knowledge_base_id, document.id)


def _details(indexed: IndexedDocument) -> dict[str, Any]:
    details = asdict(indexed.document.metadata)
    del details["page_count"]
    for name in ("created_at", "modified_at"):
        details[name] = details[name].isoformat() if details[name] else None
    details["attributes"] = dict(details["attributes"])
    return details
