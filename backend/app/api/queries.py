"""Questions and answers."""

import json
import uuid
from collections.abc import Iterator

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from backend.app.api.deps import ServicesDep, SessionDep, UserDep, limit_expensive
from backend.app.core.errors import describe
from backend.app.schemas.query import QueryRequest, QueryResponse, RetrievalResponse
from backend.app.services.access import get_query
from backend.app.services.queries import retrieval_trace, to_response

router = APIRouter(prefix="/api/query", tags=["Queries"])


@router.post("", dependencies=[Depends(limit_expensive)])
def ask(body: QueryRequest, user: UserDep, services: ServicesDep) -> QueryResponse:
    """Answer a question from a knowledge base, or only search it with ``generate: false``."""
    return services.queries.run(services.queries.prepare(user, body))


@router.post(
    "/stream",
    dependencies=[Depends(limit_expensive)],
    response_class=StreamingResponse,
    responses={200: {"content": {"text/event-stream": {}}}},
)
def ask_streaming(body: QueryRequest, user: UserDep, services: ServicesDep) -> StreamingResponse:
    """Answer a question while it is being written.

    Sends server-sent events: ``token`` with a piece of raw text, then ``result`` with the same
    body as the plain endpoint, or ``error``. Citations are checked at the end, so the text in
    ``result`` replaces the pieces.
    """
    prepared = services.queries.prepare(user, body)

    def events() -> Iterator[str]:
        try:
            for event in services.queries.stream(prepared):
                if isinstance(event, str):
                    yield _event("token", json.dumps({"text": event}))
                else:
                    yield _event("result", event.model_dump_json())
        except Exception as error:
            shown = describe(error)
            yield _event("error", json.dumps({"code": shown.code, "message": shown.message}))

    headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    return StreamingResponse(events(), media_type="text/event-stream", headers=headers)


@router.get("/{query_id}")
def get(query_id: uuid.UUID, user: UserDep, session: SessionDep) -> QueryResponse:
    """Return a past question with its answer."""
    return to_response(session, [get_query(session, user, query_id)])[0]


@router.get("/{query_id}/retrieval")
def get_retrieval(query_id: uuid.UUID, user: UserDep, session: SessionDep) -> RetrievalResponse:
    """Return every passage found for a question, with all scores and ranks."""
    return retrieval_trace(session, get_query(session, user, query_id))


def _event(name: str, data: str) -> str:
    return f"event: {name}\ndata: {data}\n\n"
