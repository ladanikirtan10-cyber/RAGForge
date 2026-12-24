"""What routes depend on: database sessions, the current user, rate limits and services."""

from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.rate_limit import RateLimiter
from backend.app.core.security import not_authenticated, read_token
from backend.app.database.session import Sessions
from backend.app.models import User
from backend.app.services.engine import EngineHost
from backend.app.services.evaluations import EvaluationService
from backend.app.services.indexing import IndexingService
from backend.app.services.queries import QueryService


class Services:
    """Everything the application creates at startup."""

    def __init__(self, settings: Settings, sessions: Sessions, host: EngineHost) -> None:
        self.settings = settings
        self.sessions = sessions
        self.host = host
        self.indexing = IndexingService(settings, sessions, host)
        self.queries = QueryService(settings, sessions, host)
        self.evaluations = EvaluationService(settings, sessions, host)
        self.limiter = RateLimiter()

    def start(self) -> None:
        """Take up unfinished work."""
        self.evaluations.resume()
        self.indexing.resume()

    def close(self) -> None:
        """Finish current work and stop."""
        self.indexing.close()
        self.evaluations.close()
        self.host.close()


def get_services(request: Request) -> Services:
    """Return the application's services."""
    services: Services = request.app.state.services
    return services


ServicesDep = Annotated[Services, Depends(get_services)]


def get_session(services: ServicesDep) -> Iterator[Session]:
    """Open a session for one request. Routes commit by themselves."""
    with services.sessions() as session:
        yield session


SessionDep = Annotated[Session, Depends(get_session)]
_bearer = HTTPBearer(auto_error=False, description="The token from /api/auth/login")


def get_current_user(
    services: ServicesDep,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> User:
    """Return the logged-in user, and count the request against their limit.

    Uses its own short session: some routes run for minutes after this.
    """
    if credentials is None:
        raise not_authenticated()
    user_id = read_token(credentials.credentials, services.settings)
    services.limiter.check(f"user:{user_id}", services.settings.rate_limit_default)
    with services.sessions() as session:
        user = session.get(User, user_id)
    if user is None:
        raise not_authenticated()
    return user


UserDep = Annotated[User, Depends(get_current_user)]


def limit_expensive(user: UserDep, services: ServicesDep) -> None:
    """Apply the limit for requests that cost real computing time."""
    services.limiter.check(f"expensive:{user.id}", services.settings.rate_limit_query)


def limit_logins(request: Request, services: ServicesDep) -> None:
    """Apply the limit against password guessing, by address."""
    address = request.client.host if request.client else "unknown"
    services.limiter.check(f"auth:{address}", services.settings.rate_limit_auth)
