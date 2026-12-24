"""Assembles the API. Start it with ``uvicorn backend.app.main:create_app --factory``."""

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from backend.app.api import (
    analytics,
    auth,
    chunking,
    conversations,
    documents,
    evaluation,
    knowledge_bases,
    queries,
    system,
)
from backend.app.api.deps import Services
from backend.app.core.config import VERSION, Settings
from backend.app.core.errors import install_error_handlers
from backend.app.core.logging import configure_logging
from backend.app.core.middleware import BodyLimitMiddleware, RequestMiddleware
from backend.app.database.session import connect
from backend.app.schemas.common import ErrorResponse
from backend.app.services.engine import EngineHost, EngineModels
from backend.app.services.engine import load_models as load_pretrained_models


def create_app(
    settings: Settings | None = None,
    load_models: Callable[[Settings], EngineModels] = load_pretrained_models,
) -> FastAPI:
    """Create the application.

    Args:
        settings: Configuration. Read from the environment by default.
        load_models: Provides the pretrained models.
    """
    settings = settings or Settings()  # type: ignore[call-arg]
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine, sessions = connect(settings.database_url)
        services = Services(settings, sessions, EngineHost(settings, sessions, load_models))
        await run_in_threadpool(services.start)
        app.state.services = services
        yield
        await run_in_threadpool(services.close)
        engine.dispose()

    app = FastAPI(
        title="RAGForge",
        version=VERSION,
        description="Build. Retrieve. Rank. Generate.",
        docs_url="/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
        lifespan=lifespan,
        responses={"4XX": {"model": ErrorResponse}, "5XX": {"model": ErrorResponse}},
    )
    install_error_handlers(app)
    app.add_middleware(BodyLimitMiddleware, max_file_bytes=settings.ingestion.max_file_bytes)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["Authorization", "Content-Type"],
    )
    app.add_middleware(RequestMiddleware)
    for module in (
        auth,
        knowledge_bases,
        documents,
        queries,
        conversations,
        chunking,
        evaluation,
        analytics,
        system,
    ):
        app.include_router(module.router)
    return app
