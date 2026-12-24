"""One shape for every error: ``{"error": {"code", "message", "details"}}``."""

import logging
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.exc import OperationalError
from starlette.exceptions import HTTPException as StarletteHTTPException

from rag_engine.embeddings import EmbeddingError
from rag_engine.generation import LLMError
from rag_engine.ingestion import IngestionError
from rag_engine.reranking import RerankingError

logger = logging.getLogger(__name__)

_INGESTION_STATUS = {
    "unsupported_format": 415,
    "content_mismatch": 415,
    "file_too_large": 413,
    "duplicate_document": 409,
}
_LLM_STATUS = {"llm_unavailable": 503, "llm_model_missing": 503, "llm_timeout": 504}
_DEFAULT_CODES = {401: "not_authenticated", 404: "not_found", 405: "method_not_allowed"}


class AppError(HTTPException):
    """An expected failure. ``code`` is stable; the message is for people."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        *,
        details: Any = None,  # noqa: ANN401 - any JSON value
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(status, message, headers)
        self.code = code
        self.message = message
        self.details = details


def not_found(what: str) -> AppError:
    """Return the error for something that does not exist or belongs to someone else."""
    return AppError(404, "not_found", f"{what} not found.")


def describe(error: Exception) -> AppError:
    """Translate any exception into the error the client gets to see."""
    match error:
        case AppError():
            return error
        case IngestionError():
            return AppError(_INGESTION_STATUS.get(error.code, 422), error.code, str(error))
        case LLMError():
            return AppError(_LLM_STATUS.get(error.code, 502), error.code, str(error))
        case EmbeddingError():
            return AppError(503, "embedding_failed", str(error))
        case RerankingError():
            return AppError(503, "reranking_failed", str(error))
        case OperationalError():
            logger.error("database_unavailable", exc_info=error)
            return AppError(503, "database_unavailable", "The database cannot be reached.")
        case _:
            logger.error("unexpected_error", exc_info=error)
            return AppError(500, "internal_error", "Something went wrong on the server.")


def error_response(error: AppError) -> JSONResponse:
    """Render an error."""
    body: dict[str, Any] = {"code": error.code, "message": error.message}
    if error.details is not None:
        body["details"] = error.details
    return JSONResponse({"error": body}, error.status_code, headers=error.headers)


def install_error_handlers(app: FastAPI) -> None:
    """Make every failure use the common shape."""

    def handle(_: Request, error: Exception) -> JSONResponse:
        return error_response(describe(error))

    def handle_http(_: Request, error: Exception) -> JSONResponse:
        if isinstance(error, AppError):
            return error_response(error)
        assert isinstance(error, StarletteHTTPException)  # noqa: S101 - narrows the type
        code = _DEFAULT_CODES.get(error.status_code, "http_error")
        return error_response(AppError(error.status_code, code, str(error.detail)))

    def handle_invalid(_: Request, error: Exception) -> JSONResponse:
        assert isinstance(error, RequestValidationError)  # noqa: S101 - narrows the type
        # The rejected input is left out: it may hold a password.
        details = [
            {"field": ".".join(str(part) for part in item["loc"][1:]), "message": item["msg"]}
            for item in error.errors()
        ]
        first = details[0]
        message = f"{first['field']}: {first['message']}" if first["field"] else first["message"]
        return error_response(AppError(422, "invalid_request", message, details=details))

    app.add_exception_handler(StarletteHTTPException, handle_http)
    app.add_exception_handler(RequestValidationError, handle_invalid)
    for kind in (IngestionError, LLMError, EmbeddingError, RerankingError, OperationalError):
        app.add_exception_handler(kind, handle)
    app.add_exception_handler(Exception, handle)
