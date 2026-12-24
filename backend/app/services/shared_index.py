"""Keeps the index in memory in step with the database, for servers that share one database."""

import threading
import uuid
from collections import defaultdict

import numpy as np
from numpy.typing import NDArray
from sqlalchemy import and_, select

from backend.app.database.session import Sessions
from backend.app.models import ChunkRow, Document, EmbeddingRow
from rag_engine.chunking import Chunk, ChunkingStrategy
from rag_engine.retrieval import Retriever

_STORED = np.dtype("<f4")


def as_chunk(row: ChunkRow) -> Chunk:
    """Return a stored chunk as the engine knows it."""
    return Chunk(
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


def vector_to_bytes(vector: NDArray[np.float32]) -> bytes:
    """Return a vector as it is stored in the database."""
    return vector.astype(_STORED).tobytes()


class SharedIndex:
    """Loads what other servers have indexed. The database is the truth, memory only a copy.

    Knowledge bases are loaded when they are first searched. After that, only documents whose
    ``index_version`` has changed are read again.
    """

    def __init__(self, sessions: Sessions, retriever: Retriever, model_id: str) -> None:
        self._sessions = sessions
        self._retriever = retriever
        self._model_id = model_id
        self._versions: defaultdict[uuid.UUID, dict[uuid.UUID, int]] = defaultdict(dict)
        self._lock = threading.Lock()

    def refresh(self, knowledge_base_id: uuid.UUID) -> None:
        """Bring one knowledge base up to date."""
        with self._lock, self._sessions() as session:
            rows = session.execute(
                select(Document.id, Document.index_version).where(
                    Document.knowledge_base_id == knowledge_base_id, Document.chunk_count > 0
                )
            )
            stored = {document_id: version for document_id, version in rows}
            known = self._versions[knowledge_base_id]
            for document_id in known.keys() - stored.keys():
                self._retriever.remove_document(str(document_id), str(knowledge_base_id))
                del known[document_id]
            changed = [i for i, version in stored.items() if known.get(i) != version]
            if not changed:
                return
            chunks: list[Chunk] = []
            vectors: dict[str, NDArray[np.float32]] = {}
            for row, vector in session.execute(
                select(ChunkRow, EmbeddingRow.vector)
                .outerjoin(
                    EmbeddingRow,
                    and_(
                        EmbeddingRow.chunk_id == ChunkRow.id, EmbeddingRow.model == self._model_id
                    ),
                )
                .where(ChunkRow.document_id.in_(changed))
            ):
                chunks.append(as_chunk(row))
                if vector is not None:
                    vectors[str(row.id)] = np.frombuffer(vector, _STORED)
            self._retriever.index(chunks, vectors)
            known.update({document_id: stored[document_id] for document_id in changed})

    def distrust(self, knowledge_base_id: uuid.UUID, document_id: uuid.UUID) -> None:
        """Read a document again before the next search, because its copy may be wrong."""
        with self._lock:
            self._versions[knowledge_base_id][document_id] = 0
