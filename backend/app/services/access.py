"""Finds things that belong to a user.

Every lookup by ID goes through here. Something owned by another user is reported exactly like
something that does not exist.
"""

import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.core.errors import not_found
from backend.app.models import Conversation, Document, Evaluation, KnowledgeBase, Query, User


def get_knowledge_base(session: Session, user: User, item_id: uuid.UUID) -> KnowledgeBase:
    """Return a knowledge base of the user."""
    item = session.scalar(
        select(KnowledgeBase).where(KnowledgeBase.id == item_id, KnowledgeBase.user_id == user.id)
    )
    if item is None:
        raise not_found("Knowledge base")
    return item


def get_document(session: Session, user: User, item_id: uuid.UUID) -> Document:
    """Return a document of the user."""
    item = session.scalar(
        select(Document)
        .join(KnowledgeBase, Document.knowledge_base_id == KnowledgeBase.id)
        .where(Document.id == item_id, KnowledgeBase.user_id == user.id)
    )
    if item is None:
        raise not_found("Document")
    return item


def get_conversation(session: Session, user: User, item_id: uuid.UUID) -> Conversation:
    """Return a conversation of the user."""
    item = session.scalar(
        select(Conversation)
        .join(KnowledgeBase, Conversation.knowledge_base_id == KnowledgeBase.id)
        .where(Conversation.id == item_id, KnowledgeBase.user_id == user.id)
    )
    if item is None:
        raise not_found("Conversation")
    return item


def get_query(session: Session, user: User, item_id: uuid.UUID) -> Query:
    """Return a query of the user."""
    item = session.scalar(
        select(Query)
        .join(KnowledgeBase, Query.knowledge_base_id == KnowledgeBase.id)
        .where(Query.id == item_id, KnowledgeBase.user_id == user.id)
    )
    if item is None:
        raise not_found("Query")
    return item


def get_evaluation(session: Session, user: User, item_id: uuid.UUID) -> Evaluation:
    """Return an evaluation of the user."""
    item = session.scalar(
        select(Evaluation)
        .join(KnowledgeBase, Evaluation.knowledge_base_id == KnowledgeBase.id)
        .where(Evaluation.id == item_id, KnowledgeBase.user_id == user.id)
    )
    if item is None:
        raise not_found("Evaluation")
    return item
