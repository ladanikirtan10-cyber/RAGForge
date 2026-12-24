"""Request logging, security headers and body size limits."""

import logging
import time
import uuid
from contextvars import ContextVar

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from backend.app.core.errors import AppError, error_response
from backend.app.core.logging import request_id

logger = logging.getLogger(__name__)

vercel_identity: ContextVar[str | None] = ContextVar("vercel_identity", default=None)
"""The token with which Vercel vouches for this deployment, during a request."""

UPLOAD_PATH = "/api/documents/upload"
_MEBIBYTE = 1024 * 1024
_MAX_BODY = 5 * _MEBIBYTE

_HEADERS = [
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"no-referrer"),
]


class RequestMiddleware:
    """Gives each request an ID, logs its outcome and adds security headers.

    Logs hold no query strings, bodies or questions, which may be confidential.
    """

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Handle one request."""
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        identifier = uuid.uuid4().hex[:16]
        token = request_id.set(identifier)
        identity = dict(scope["headers"]).get(b"x-vercel-oidc-token")
        identity_token = vercel_identity.set(identity.decode("latin-1") if identity else None)
        started = time.perf_counter()
        status = 500

        async def send_with_headers(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                message["headers"] = [
                    *message.get("headers", []),
                    *_HEADERS,
                    (b"x-request-id", identifier.encode()),
                ]
            await send(message)

        try:
            await self._app(scope, receive, send_with_headers)
        finally:
            logger.info(
                "request",
                extra={
                    "method": scope["method"],
                    "path": scope["path"],
                    "status": status,
                    "ms": round((time.perf_counter() - started) * 1000, 1),
                },
            )
            request_id.reset(token)
            vercel_identity.reset(identity_token)


class BodyLimitMiddleware:
    """Stops reading a request body that is too large, whatever length it claims to have."""

    def __init__(self, app: ASGIApp, max_file_bytes: int) -> None:
        self._app = app
        self._max_upload = max_file_bytes + _MEBIBYTE  # room for the form around the file

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Handle one request."""
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        if scope["path"] == UPLOAD_PATH:
            limit, code = self._max_upload, "file_too_large"
        else:
            limit, code = _MAX_BODY, "request_too_large"
        error = AppError(413, code, f"The request is larger than {limit // _MEBIBYTE} MB.")
        claimed = dict(scope["headers"]).get(b"content-length", b"0")
        if claimed.isdigit() and int(claimed) > limit:
            await error_response(error)(scope, receive, send)
            return
        read = 0

        async def limited_receive() -> Message:
            nonlocal read
            message = await receive()
            read += len(message.get("body", b""))
            if read > limit:
                raise error
            return message

        await self._app(scope, limited_receive, send)
