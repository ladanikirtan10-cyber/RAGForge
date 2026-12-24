"""Conversations."""

import uuid
from typing import Any

from fastapi import APIRouter
from sqlalchemy import Select, delete, func, select

from backend.app.api.deps import SessionDep, UserDep
from backend.app.models import Conversation, KnowledgeBase, Message, Query
from backend.app.schemas.common import Limit, Offset, Page
from backend.app.schemas.query import (
    ConversationCreate,
    ConversationDetail,
    ConversationResponse,
    MessageResponse,
)
from backend.app.services.access import get_conversation, get_knowledge_base
from backend.app.services.queries import to_response

router = APIRouter(prefix="/api/conversations", tags=["Conversations"])


@router.post("", status_code=201)
def create(body: ConversationCreate, user: UserDep, session: SessionDep) -> ConversationResponse:
    """Start a conversation about a knowledge base."""
    get_knowledge_base(session, user, body.knowledge_base_id)
    item = Conversation(knowledge_base_id=body.knowledge_base_id, title=body.title.strip())
    session.add(item)
    session.commit()
    session.refresh(item)
    return _response(item, 0)


@router.get("")
def list_all(
    user: UserDep,
    session: SessionDep,
    knowledge_base_id: uuid.UUID | None = None,
    limit: Limit = 20,
    offset: Offset = 0,
) -> Page[ConversationResponse]:
    """List conversations, the most recently used first."""
    query: Select[Any] = (
        select(Conversation)
        .join(KnowledgeBase, Conversation.knowledge_base_id == KnowledgeBase.id)
        .where(KnowledgeBase.user_id == user.id)
    )
    if knowledge_base_id:
        query = query.where(Conversation.knowledge_base_id == knowledge_base_id)
    total = session.scalar(select(func.count()).select_from(query.subquery())) or 0
    messages = (
        select(func.count())
        .where(Message.conversation_id == Conversation.id)
        .correlate(Conversation)
        .scalar_subquery()
    )
    rows = session.execute(
        query.add_columns(messages)
        .order_by(Conversation.updated_at.desc(), Conversation.id)
        .limit(limit)
        .offset(offset)
    )
    items = [_response(item, count) for item, count in rows]
    return Page(items=items, total=total, limit=limit, offset=offset)


@router.get("/{conversation_id}")
def get(conversation_id: uuid.UUID, user: UserDep, session: SessionDep) -> ConversationDetail:
    """Return a conversation with its messages and their evidence."""
    item = get_conversation(session, user, conversation_id)
    rows = session.execute(
        select(Message, Query)
        .outerjoin(Query, Message.query_id == Query.id)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.id)
    ).all()
    queries = {
        response.id: response
        for response in to_response(session, [query for _, query in rows if query is not None])
    }
    messages = [
        MessageResponse(
            id=message.id,
            role=message.role,
            content=message.content,
            query=queries.get(message.query_id) if message.query_id else None,
            created_at=message.created_at,
        )
        for message, _ in rows
    ]
    return ConversationDetail(**_response(item, len(messages)).model_dump(), messages=messages)


@router.delete("/{conversation_id}", status_code=204)
def remove(conversation_id: uuid.UUID, user: UserDep, session: SessionDep) -> None:
    """Delete a conversation. Its queries stay in the statistics."""
    session.delete(get_conversation(session, user, conversation_id))
    session.commit()


@router.delete("/{conversation_id}/messages", status_code=204)
def clear(conversation_id: uuid.UUID, user: UserDep, session: SessionDep) -> None:
    """Forget the messages but keep the conversation. Documents are not affected."""
    item = get_conversation(session, user, conversation_id)
    session.execute(delete(Message).where(Message.conversation_id == item.id))
    session.commit()


def _response(item: Conversation, message_count: int) -> ConversationResponse:
    columns = {c.key: getattr(item, c.key) for c in Conversation.__table__.columns}
    return ConversationResponse.model_validate(columns | {"message_count": message_count})
