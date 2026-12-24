"""Chunking previews."""

import dataclasses
import uuid

from fastapi import APIRouter, Depends

from backend.app.api.deps import ServicesDep, UserDep, limit_expensive
from backend.app.schemas.knowledge import (
    ChunkingPreviewRequest,
    ChunkingPreviewResponse,
    PreviewChunk,
)
from backend.app.services.access import get_document
from backend.app.services.indexing import file_path
from rag_engine.ingestion import DocumentFormat, DocumentMetadata, IngestedDocument, TextSegment

router = APIRouter(prefix="/api/chunking", tags=["Chunking"])

_MAX_CHARACTERS = 100_000


@router.post("/preview", dependencies=[Depends(limit_expensive)])
def preview(
    body: ChunkingPreviewRequest, user: UserDep, services: ServicesDep
) -> ChunkingPreviewResponse:
    """Show how a text would be divided, without storing anything."""
    engine = services.host.get()
    if body.document_id:
        with services.sessions() as session:
            row = get_document(session, user, body.document_id)
        path = file_path(services.settings, row)
        document = engine.ingestor.ingest(path, filename=row.filename, document_id=str(row.id))
    else:
        document = _pasted(body.text or "")
    excerpt = _beginning(document)
    chunks = engine.pipeline()[0].chunk(excerpt, "preview", body.config).chunks
    lengths = [len(chunk.text) for chunk in chunks]
    tokens = engine.embedder.count_tokens([chunk.text for chunk in chunks])
    return ChunkingPreviewResponse(
        text=excerpt.text,
        is_excerpt=excerpt is not document,
        chunk_count=len(chunks),
        average_characters=sum(lengths) / len(lengths),
        min_characters=min(lengths),
        max_characters=max(lengths),
        max_tokens=engine.embedder.max_tokens,
        chunks=[
            PreviewChunk(
                index=chunk.index,
                text=chunk.text,
                char_start=chunk.char_start,
                char_end=chunk.char_end,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                token_count=count,
            )
            for chunk, count in zip(chunks, tokens, strict=True)
        ],
    )


def _pasted(text: str) -> IngestedDocument:
    return IngestedDocument(
        document_id=str(uuid.uuid4()),
        filename="pasted.txt",
        format=DocumentFormat.TXT,
        size_bytes=len(text.encode()),
        sha256="",
        text=text,
        segments=(TextSegment(0, len(text)),),
        metadata=DocumentMetadata(),
    )


def _beginning(document: IngestedDocument) -> IngestedDocument:
    if len(document.text) <= _MAX_CHARACTERS:
        return document
    segments = tuple(
        dataclasses.replace(segment, char_end=min(segment.char_end, _MAX_CHARACTERS))
        for segment in document.segments
        if segment.char_start < _MAX_CHARACTERS
    )
    return dataclasses.replace(document, text=document.text[:_MAX_CHARACTERS], segments=segments)
