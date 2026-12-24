"""Database tables."""

from backend.app.models.base import Base
from backend.app.models.conversation import (
    Conversation,
    Message,
    Query,
    QueryStatus,
    RetrievalLog,
)
from backend.app.models.evaluation import Evaluation, EvaluationResult, EvaluationStatus
from backend.app.models.knowledge import (
    ChunkRow,
    Document,
    DocumentFile,
    DocumentStatus,
    EmbeddingRow,
    KnowledgeBase,
)
from backend.app.models.user import User

__all__ = [
    "Base",
    "ChunkRow",
    "Conversation",
    "Document",
    "DocumentFile",
    "DocumentStatus",
    "EmbeddingRow",
    "Evaluation",
    "EvaluationResult",
    "EvaluationStatus",
    "KnowledgeBase",
    "Message",
    "Query",
    "QueryStatus",
    "RetrievalLog",
    "User",
]
