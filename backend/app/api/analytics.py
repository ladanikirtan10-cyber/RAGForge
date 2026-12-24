"""Analytics."""

from fastapi import APIRouter

from backend.app.api.deps import SessionDep, UserDep
from backend.app.schemas.insights import (
    OverviewResponse,
    PerformanceAnalytics,
    RetrievalAnalytics,
)
from backend.app.services import analytics

router = APIRouter(prefix="/api/analytics", tags=["Analytics"])


@router.get("/overview")
def overview(user: UserDep, session: SessionDep) -> OverviewResponse:
    """Return totals and recent activity."""
    return analytics.overview(session, user)


@router.get("/retrieval")
def retrieval(user: UserDep, session: SessionDep) -> RetrievalAnalytics:
    """Return how searches were made and how they ended."""
    return analytics.retrieval(session, user)


@router.get("/performance")
def performance(user: UserDep, session: SessionDep) -> PerformanceAnalytics:
    """Return latencies by stage."""
    return analytics.performance(session, user)
