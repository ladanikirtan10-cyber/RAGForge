"""Knowledge bases."""

import uuid
from typing import Any

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.app.api.deps import ServicesDep, SessionDep, UserDep, limit_expensive
from backend.app.core.errors import AppError
from backend.app.models import Document, KnowledgeBase, User
from backend.app.schemas.knowledge import (
    KnowledgeBaseCreate,
    KnowledgeBaseResponse,
    KnowledgeBaseUpdate,
    ReindexResponse,
)
from backend.app.services.access import get_knowledge_base
from backend.app.services.documents import delete_folder
from rag_engine.chunking import ChunkingConfig, ChunkingStrategy

router = APIRouter(prefix="/api/knowledge-bases", tags=["Knowledge bases"])


@router.post("", status_code=201)
def create(body: KnowledgeBaseCreate, user: UserDep, session: SessionDep) -> KnowledgeBaseResponse:
    """Create a knowledge base."""
    item = KnowledgeBase(user_id=user.id, **body.model_dump(mode="json"))
    session.add(item)
    _commit(session)
    return _responses(session, user, item.id)[0]


@router.get("")
def list_all(user: UserDep, session: SessionDep) -> list[KnowledgeBaseResponse]:
    """List the user's knowledge bases by name."""
    return _responses(session, user)


@router.get("/{knowledge_base_id}")
def get(knowledge_base_id: uuid.UUID, user: UserDep, session: SessionDep) -> KnowledgeBaseResponse:
    """Return one knowledge base."""
    get_knowledge_base(session, user, knowledge_base_id)
    return _responses(session, user, knowledge_base_id)[0]


@router.patch("/{knowledge_base_id}")
def update(
    knowledge_base_id: uuid.UUID, body: KnowledgeBaseUpdate, user: UserDep, session: SessionDep
) -> KnowledgeBaseResponse:
    """Change a knowledge base. New chunking settings take effect when documents are indexed."""
    item = get_knowledge_base(session, user, knowledge_base_id)
    for name, value in body.model_dump(mode="json", exclude_none=True).items():
        setattr(item, name, value)
    try:
        ChunkingConfig(
            ChunkingStrategy(item.chunking_strategy), item.chunk_size, item.chunk_overlap
        )
    except ValueError as error:
        raise AppError(422, "invalid_request", str(error)) from error
    _commit(session)
    return _responses(session, user, knowledge_base_id)[0]


@router.delete("/{knowledge_base_id}", status_code=204)
def delete(
    knowledge_base_id: uuid.UUID, user: UserDep, session: SessionDep, services: ServicesDep
) -> None:
    """Delete a knowledge base with its documents, conversations and evaluations."""
    session.delete(get_knowledge_base(session, user, knowledge_base_id))
    session.commit()
    services.indexing.forget(knowledge_base_id)
    delete_folder(services.settings, knowledge_base_id)


@router.post(
    "/{knowledge_base_id}/reindex", status_code=202, dependencies=[Depends(limit_expensive)]
)
def reindex(
    knowledge_base_id: uuid.UUID, user: UserDep, session: SessionDep, services: ServicesDep
) -> ReindexResponse:
    """Index all documents again, with the current chunking settings."""
    get_knowledge_base(session, user, knowledge_base_id)
    ids = session.scalars(
        select(Document.id).where(Document.knowledge_base_id == knowledge_base_id)
    )
    queued = services.indexing.request_reindex(session, list(ids))
    session.commit()
    for document_id in queued:
        services.indexing.submit(document_id)
    return ReindexResponse(queued=len(queued))


def _commit(session: Session) -> None:
    try:
        session.commit()
    except IntegrityError as error:
        raise AppError(
            409, "name_taken", "You already have a knowledge base with this name."
        ) from error


def _responses(
    session: Session, user: User, knowledge_base_id: uuid.UUID | None = None
) -> list[KnowledgeBaseResponse]:
    query = (
        select(
            KnowledgeBase,
            func.count(Document.id),
            func.coalesce(func.sum(Document.chunk_count), 0),
        )
        .outerjoin(Document, Document.knowledge_base_id == KnowledgeBase.id)
        .where(KnowledgeBase.user_id == user.id)
        .group_by(KnowledgeBase.id)
        .order_by(func.lower(KnowledgeBase.name))
    )
    if knowledge_base_id:
        query = query.where(KnowledgeBase.id == knowledge_base_id)
    responses = []
    for item, documents, chunks in session.execute(query):
        columns: dict[str, Any] = {
            column.key: getattr(item, column.key) for column in KnowledgeBase.__table__.columns
        }
        columns |= {"document_count": documents, "chunk_count": chunks}
        responses.append(KnowledgeBaseResponse.model_validate(columns))
    return responses
