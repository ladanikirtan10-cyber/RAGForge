"""Documents and their chunks."""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile
from sqlalchemy import func, select

from backend.app.api.deps import ServicesDep, SessionDep, UserDep, limit_expensive
from backend.app.core.errors import AppError
from backend.app.models import ChunkRow, Document, DocumentStatus, KnowledgeBase
from backend.app.schemas.common import Limit, Offset, Page
from backend.app.schemas.knowledge import ChunkResponse, DocumentResponse
from backend.app.services.access import get_document, get_knowledge_base
from backend.app.services.documents import delete_file, store_upload

router = APIRouter(prefix="/api/documents", tags=["Documents"])


@router.post("/upload", status_code=202, dependencies=[Depends(limit_expensive)])
def upload(
    knowledge_base_id: Annotated[uuid.UUID, Form()],
    file: Annotated[UploadFile, File(description="A PDF, DOCX, TXT or CSV file")],
    user: UserDep,
    services: ServicesDep,
) -> DocumentResponse:
    """Upload a document. It is indexed in the background; poll it to follow the status."""
    with services.sessions() as session:
        get_knowledge_base(session, user, knowledge_base_id)
    document = store_upload(
        services.settings,
        services.sessions,
        knowledge_base_id,
        file.file,
        file.filename or "",
        file.content_type,
    )
    response = DocumentResponse.model_validate(document)
    services.indexing.submit(document.id)
    return response


@router.get("")
def list_all(
    user: UserDep,
    session: SessionDep,
    knowledge_base_id: uuid.UUID | None = None,
    status: DocumentStatus | None = None,
    search: Annotated[str | None, Query(max_length=200, description="Part of the name")] = None,
    limit: Limit = 20,
    offset: Offset = 0,
) -> Page[DocumentResponse]:
    """List documents, newest first."""
    query = (
        select(Document)
        .join(KnowledgeBase, Document.knowledge_base_id == KnowledgeBase.id)
        .where(KnowledgeBase.user_id == user.id)
    )
    if knowledge_base_id:
        query = query.where(Document.knowledge_base_id == knowledge_base_id)
    if status:
        query = query.where(Document.status == status)
    if search:
        query = query.where(Document.filename.icontains(search, autoescape=True))
    total = session.scalar(select(func.count()).select_from(query.subquery())) or 0
    rows = session.scalars(
        query.order_by(Document.created_at.desc(), Document.id).limit(limit).offset(offset)
    )
    items = [DocumentResponse.model_validate(row) for row in rows]
    return Page(items=items, total=total, limit=limit, offset=offset)


@router.get("/{document_id}")
def get(document_id: uuid.UUID, user: UserDep, session: SessionDep) -> DocumentResponse:
    """Return one document with its metadata and indexing status."""
    return DocumentResponse.model_validate(get_document(session, user, document_id))


@router.get("/{document_id}/chunks")
def list_chunks(
    document_id: uuid.UUID,
    user: UserDep,
    session: SessionDep,
    limit: Limit = 50,
    offset: Offset = 0,
) -> Page[ChunkResponse]:
    """List the indexed chunks of a document in order."""
    get_document(session, user, document_id)
    query = select(ChunkRow).where(ChunkRow.document_id == document_id)
    total = session.scalar(select(func.count()).select_from(query.subquery())) or 0
    rows = session.scalars(query.order_by(ChunkRow.chunk_index).limit(limit).offset(offset))
    items = [ChunkResponse.model_validate(row) for row in rows]
    return Page(items=items, total=total, limit=limit, offset=offset)


@router.delete("/{document_id}", status_code=204)
def delete(
    document_id: uuid.UUID, user: UserDep, session: SessionDep, services: ServicesDep
) -> None:
    """Delete a document, its chunks, its vectors and its file."""
    document = get_document(session, user, document_id)
    session.delete(document)
    session.commit()
    services.indexing.forget(document.knowledge_base_id, document_id)
    delete_file(services.settings, document)


@router.post("/{document_id}/reindex", status_code=202, dependencies=[Depends(limit_expensive)])
def reindex(
    document_id: uuid.UUID, user: UserDep, session: SessionDep, services: ServicesDep
) -> DocumentResponse:
    """Index a document again, with the current settings of its knowledge base."""
    document = get_document(session, user, document_id)
    if not services.indexing.request_reindex(session, [document_id]):
        raise AppError(409, "already_indexing", "The document is already being indexed.")
    session.commit()
    session.refresh(document)
    response = DocumentResponse.model_validate(document)
    services.indexing.submit(document_id)
    return response
