"""Settings and health."""

import platform
from urllib.parse import urlsplit

from fastapi import APIRouter, Response
from sqlalchemy import func, select, text, update
from sqlalchemy.exc import SQLAlchemyError

from backend.app.api.deps import ServicesDep, SessionDep, UserDep
from backend.app.core.config import VERSION
from backend.app.models import ChunkRow, KnowledgeBase, User
from backend.app.schemas.insights import (
    EmbeddingSettings,
    HealthResponse,
    IndexSettings,
    LLMSettings,
    ModelsResponse,
    SettingsResponse,
)
from backend.app.schemas.query import Preferences
from rag_engine.generation import LLMError
from rag_engine.ingestion import DocumentFormat

router = APIRouter(prefix="/api", tags=["System"])


@router.get("/health", responses={503: {"model": HealthResponse}})
def health(services: ServicesDep, response: Response) -> HealthResponse:
    """Report whether the API can work. Returns 503 if the database is down."""
    try:
        with services.sessions() as session:
            session.execute(text("SELECT 1"))
        database = "ok"
    except SQLAlchemyError:
        database = "unavailable"
        response.status_code = 503
    engine = services.host.status
    healthy = database == "ok" and engine != "failed"
    return HealthResponse(
        status="ok" if healthy else "degraded", version=VERSION, database=database, engine=engine
    )


@router.get("/settings")
def get_settings(user: UserDep, services: ServicesDep, session: SessionDep) -> SettingsResponse:
    """Return the server's configuration, without secrets."""
    settings = services.settings
    engine = services.host.get_if_ready()
    address = urlsplit(settings.llm_base_url)
    host = address.netloc.rpartition("@")[2]  # without any password in the address
    vectors = session.scalar(
        select(func.count())
        .select_from(ChunkRow)
        .join(KnowledgeBase, ChunkRow.knowledge_base_id == KnowledgeBase.id)
        .where(KnowledgeBase.user_id == user.id)
    )
    return SettingsResponse(
        version=VERSION,
        python=platform.python_version(),
        embedding=EmbeddingSettings(
            model=settings.embedding_model,
            dimension=engine.embedder.dimension if engine else None,
            max_tokens=engine.embedder.max_tokens if engine else None,
        ),
        reranker_model=settings.reranker_model,
        llm=LLMSettings(
            provider=settings.llm_provider,
            base_url=f"{address.scheme}://{host}{address.path}",
            model=settings.llm_model,
            context_window=settings.llm_context_window,
        ),
        bm25_k1=settings.bm25_k1,
        bm25_b=settings.bm25_b,
        max_file_mb=settings.max_file_mb,
        supported_formats=[document_format.value for document_format in DocumentFormat],
        index=IndexSettings(vectors=vectors or 0, engine=services.host.status),
    )


@router.get("/settings/models")
def list_models(_: UserDep, services: ServicesDep) -> ModelsResponse:
    """Ask the language model provider which models it has."""
    try:
        models = services.host.get().make_llm(None).list_models()
    except LLMError as error:
        return ModelsResponse(available=False, models=[], error=str(error))
    return ModelsResponse(available=True, models=models, error=None)


@router.get("/settings/preferences")
def get_preferences(user: UserDep) -> Preferences:
    """Return the user's default settings for questions."""
    return Preferences(**user.preferences)


@router.put("/settings/preferences")
def put_preferences(body: Preferences, user: UserDep, session: SessionDep) -> Preferences:
    """Replace the user's default settings for questions."""
    session.execute(
        update(User).where(User.id == user.id).values(preferences=body.model_dump(mode="json"))
    )
    session.commit()
    return body
